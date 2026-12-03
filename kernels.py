"""Fused GPU kernels of the latent losses (#513, implement brief round 7).

The kernels give the numbers of their twins in loss.py to the float32 rounding (the order of the sums changes), except
the TF32 products of series_lse. They also keep the memory of a step small.

- series_lse: the log sum exp of the series negatives (loss.xs_lse) in one pass over the keys, as a flash attention.
  loss.xs_lse writes and reads a Gram matrix of [B, 8, T - 1, T] values for each chunk of 8 rows, 3 times (the
  forward, the forward again under the gradient checkpoint, the backward). The kernel keeps each tile of the Gram
  matrix in the registers. Its forward also gives the softmax mean of the keys, thus the backward is a product. Its
  products are TF32 (SERIES_PRECISION): this is the only kernel here with less than float32 products.
- ecf: the sums of cos(s w) and sin(s w) of SIGReg (loss.sigreg) without the [M, N, 17] tensor of loss.sigreg.

The kernels need a CUDA tensor and Triton. On the CPU, loss.py runs its own code.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:   # no Triton: loss.py runs its own code
    triton = None

if triton is not None and os.environ.get("TRITON_INTERPRET") == "1":
    # The CPU interpreter of Triton (tests) has no libdevice.
    @triton.jit
    def _exp(x):
        return tl.exp(x)

    @triton.jit
    def _log(x):
        return tl.log(x)

    @triton.jit
    def _cos(x):
        return tl.cos(x)

    @triton.jit
    def _sin(x):
        return tl.sin(x)
elif triton is not None:
    # The precise float32 functions of CUDA (libdevice), as in torch.
    @triton.jit
    def _exp(x):
        return libdevice.exp(x)

    @triton.jit
    def _log(x):
        return libdevice.log(x)

    @triton.jit
    def _cos(x):
        return libdevice.cos(x)

    @triton.jit
    def _sin(x):
        return libdevice.sin(x)

BH = 64            # the latent dimensions of one tile of series_lse
MAX_CHUNKS = 8     # series_lse: latents of up to 8 x 64 = 512 dimensions
# The products of series_lse on the tensor cores. TF32 keeps 10 bits of each float32 value (bf16 keeps 7). At the
# size of the runs (64 rows of 256 patches, width 320, tau 1 or 0.3), the log sum exp moves by at most 1e-5 of its
# value and the gradient of the term by 1e-3 of its norm. "tf32x3" (3 TF32 products) gives the float32 products to
# the float32 rounding in 1.9 times the time, "ieee" the float32 products of torch in 4.4 times the time.
SERIES_PRECISION = "tf32"


def available(*tensors):
    """True when the kernels can run on these tensors: CUDA float32 tensors, and Triton."""
    return triton is not None and all(t.is_cuda and t.dtype == torch.float32 for t in tensors)


# ----------------------------------------------------------------------------- the series negatives

if triton is not None:
    @triton.jit
    def _tile_dot(S, Q, K, q_rows, k_rows, q_ok, k_ok, c, H, s_qn, s_kn, BH: tl.constexpr, PREC: tl.constexpr):
        """S + Q[q_rows, chunk c] @ K[k_rows, chunk c]^T."""
        h = c * BH + tl.arange(0, BH)
        q = tl.load(Q + q_rows[:, None] * s_qn + h[None, :], mask=q_ok[:, None] & (h[None, :] < H), other=0.0)
        k = tl.load(K + k_rows[:, None] * s_kn + h[None, :], mask=k_ok[:, None] & (h[None, :] < H), other=0.0)
        return tl.dot(q, tl.trans(k), S, input_precision=PREC)

    @triton.jit
    def _tile_pv(acc, alpha, p, K, k_rows, k_ok, c, H, s_kn, BH: tl.constexpr, PREC: tl.constexpr):
        """acc * alpha + p @ K[k_rows, chunk c]."""
        h = c * BH + tl.arange(0, BH)
        k = tl.load(K + k_rows[:, None] * s_kn + h[None, :], mask=k_ok[:, None] & (h[None, :] < H), other=0.0)
        return tl.dot(p, k, acc * alpha[:, None], input_precision=PREC)

    @triton.jit
    def _store_chunk(O, acc, inv_l, rows, ok, c, H, s_on, BH: tl.constexpr):
        h = c * BH + tl.arange(0, BH)
        tl.store(O + rows[:, None] * s_on + h[None, :], acc * inv_l[:, None], mask=ok[:, None] & (h[None, :] < H))

    @triton.jit
    def _series_fwd(Q, K, KPAD, LSE, O, tau, n_q, n_key, row_keys, H, s_qb, s_qc, s_qn, s_kc, s_kn, s_ob, s_oc,
                    s_on, BM: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr, NH: tl.constexpr,
                    PREC: tl.constexpr):
        """One block of BM anchors of row b and channel c against the keys of channel c of every other row: the log
        sum exp of (q . k) / tau over the kept keys, and the softmax mean of the kept keys. NH chunks of BH
        dimensions, NH <= 8."""
        b, c = tl.program_id(1), tl.program_id(2)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        q_ok = rows < n_q
        Qb, Ob = Q + b * s_qb + c * s_qc, O + b * s_ob + c * s_oc
        K, KPAD, LSE = K + c * s_kc, KPAD + c * n_key, LSE + (b * tl.num_programs(2) + c) * n_q
        m_i = tl.full([BM], float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        a0 = tl.zeros([BM, BH], tl.float32)
        a1 = tl.zeros([BM, BH], tl.float32)
        a2 = tl.zeros([BM, BH], tl.float32)
        a3 = tl.zeros([BM, BH], tl.float32)
        a4 = tl.zeros([BM, BH], tl.float32)
        a5 = tl.zeros([BM, BH], tl.float32)
        a6 = tl.zeros([BM, BH], tl.float32)
        a7 = tl.zeros([BM, BH], tl.float32)
        own = b * row_keys
        for start in range(0, n_key, BN):
            keys = start + tl.arange(0, BN)
            in_range = keys < n_key
            kept = in_range & ((keys < own) | (keys >= own + row_keys))
            kept = kept & (tl.load(KPAD + keys, mask=in_range, other=1) == 0)
            s = tl.zeros([BM, BN], tl.float32)
            for j in tl.static_range(NH):
                s = _tile_dot(s, Qb, K, rows, keys, q_ok, in_range, j, H, s_qn, s_kn, BH, PREC)
            s = tl.where(kept[None, :], s / tau, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            base = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = _exp(m_i - base)
            p = _exp(s - base[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new
            a0 = _tile_pv(a0, alpha, p, K, keys, in_range, 0, H, s_kn, BH, PREC)
            if NH > 1:
                a1 = _tile_pv(a1, alpha, p, K, keys, in_range, 1, H, s_kn, BH, PREC)
            if NH > 2:
                a2 = _tile_pv(a2, alpha, p, K, keys, in_range, 2, H, s_kn, BH, PREC)
            if NH > 3:
                a3 = _tile_pv(a3, alpha, p, K, keys, in_range, 3, H, s_kn, BH, PREC)
            if NH > 4:
                a4 = _tile_pv(a4, alpha, p, K, keys, in_range, 4, H, s_kn, BH, PREC)
            if NH > 5:
                a5 = _tile_pv(a5, alpha, p, K, keys, in_range, 5, H, s_kn, BH, PREC)
            if NH > 6:
                a6 = _tile_pv(a6, alpha, p, K, keys, in_range, 6, H, s_kn, BH, PREC)
            if NH > 7:
                a7 = _tile_pv(a7, alpha, p, K, keys, in_range, 7, H, s_kn, BH, PREC)
        lse = tl.where(l_i > 0, m_i + _log(l_i), float("-inf"))
        tl.store(LSE + rows, lse, mask=q_ok)
        inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        _store_chunk(Ob, a0, inv_l, rows, q_ok, 0, H, s_on, BH)
        if NH > 1:
            _store_chunk(Ob, a1, inv_l, rows, q_ok, 1, H, s_on, BH)
        if NH > 2:
            _store_chunk(Ob, a2, inv_l, rows, q_ok, 2, H, s_on, BH)
        if NH > 3:
            _store_chunk(Ob, a3, inv_l, rows, q_ok, 3, H, s_on, BH)
        if NH > 4:
            _store_chunk(Ob, a4, inv_l, rows, q_ok, 4, H, s_on, BH)
        if NH > 5:
            _store_chunk(Ob, a5, inv_l, rows, q_ok, 5, H, s_on, BH)
        if NH > 6:
            _store_chunk(Ob, a6, inv_l, rows, q_ok, 6, H, s_on, BH)
        if NH > 7:
            _store_chunk(Ob, a7, inv_l, rows, q_ok, 7, H, s_on, BH)


def series_lse_forward(anchor, key, pad, tau, block=(32, 32), warps=4, stages=1, precision=SERIES_PRECISION):
    """(lse [B, T - 1, C], the softmax mean of the keys [B, T - 1, C, H]) of loss.xs_lse: for each anchor (b, t, c),
    over every key (b', l, c) of the same channel with b' != b and no padding. ``precision``: that of the products
    (SERIES_PRECISION)."""
    B, Ta, C, H = anchor.shape
    T = key.shape[1]
    if H > BH * MAX_CHUNKS:
        raise ValueError(f"series_lse: latents of at most {BH * MAX_CHUNKS} dimensions, not {H}")
    q = anchor.permute(0, 2, 1, 3)                                   # [B, C, T - 1, H]
    if q.stride(-1) != 1:
        q = q.contiguous()
    k = key.permute(2, 0, 1, 3).reshape(C, B * T, H).contiguous()   # [C, B * T, H]
    kpad = pad.permute(2, 0, 1).reshape(C, B * T).to(torch.int8).contiguous()
    lse = torch.empty(B, C, Ta, device=anchor.device, dtype=torch.float32)
    mean = torch.empty(B, C, Ta, H, device=anchor.device, dtype=torch.float32)
    BM, BN = block
    grid = (triton.cdiv(Ta, BM), B, C)
    args = (q, k, kpad, lse, mean, float(tau), Ta, B * T, T, H, q.stride(0), q.stride(1), q.stride(2), k.stride(0),
            k.stride(1), mean.stride(0), mean.stride(1), mean.stride(2))
    _series_fwd[grid](*args, BM=BM, BN=BN, BH=BH, NH=triton.cdiv(H, BH), PREC=precision, num_warps=warps,
                      num_stages=stages)
    return lse.permute(0, 2, 1), mean.permute(0, 2, 1, 3)


class SeriesLSE(torch.autograd.Function):
    """loss.xs_lse with the gradient to the anchors. The keys take no gradient: they are the teacher latents."""

    @staticmethod
    def forward(ctx, anchor, key, pad, tau):
        lse, mean = series_lse_forward(anchor, key, pad, tau)
        ctx.save_for_backward(lse, mean)
        ctx.tau = tau
        return lse

    @staticmethod
    def backward(ctx, grad):
        lse, mean = ctx.saved_tensors
        # The gradient of an anchor with no kept key is 0, as in loss.xs_lse (masked_fill drops it).
        grad = torch.where(lse == float("-inf"), torch.zeros_like(grad), grad)
        return (grad.unsqueeze(-1) * mean) / ctx.tau, None, None, None


def series_lse(anchor, key, pad, tau):
    """loss.xs_lse in one pass: [B, T - 1, C]."""
    if key.requires_grad:
        raise ValueError("series_lse: the keys take no gradient (the teacher latents)")
    return SeriesLSE.apply(anchor, key, pad, tau)


# ----------------------------------------------------------------------------- the sums of SIGReg

if triton is not None:
    @triton.jit
    def _ecf_fwd(S, OMEGA, KEEP, RE, IM, M, N, s_sm, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        """Program (m block, n block): for each knot k, the sums over the kept n of the block of cos(s[m, n] w_k) and
        sin(s[m, n] w_k), in RE and IM [n blocks, M, K]."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        nb = tl.program_id(1)
        cols = nb * BN + tl.arange(0, BN)
        ok = (rows[:, None] < M) & (cols[None, :] < N)
        ok = ok & (tl.load(KEEP + cols, mask=cols < N, other=0) != 0)[None, :]
        s = tl.load(S + rows[:, None] * s_sm + cols[None, :], mask=ok, other=0.0)
        out = nb * M * K + rows * K
        for k in tl.static_range(K):
            ws = s * tl.load(OMEGA + k)
            tl.store(RE + out + k, tl.sum(tl.where(ok, _cos(ws), 0.0), 1), mask=rows < M)
            tl.store(IM + out + k, tl.sum(tl.where(ok, _sin(ws), 0.0), 1), mask=rows < M)

    @triton.jit
    def _ecf_bwd(S, OMEGA, KEEP, GRE, GIM, GS, M, N, s_sm, s_gm, K: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr):
        """The gradient of the sums to s: sum over k of w_k (cos(s w_k) g_im[m, k] - sin(s w_k) g_re[m, k]) for a kept
        n, else 0."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        ok = (rows[:, None] < M) & (cols[None, :] < N)
        keep = tl.load(KEEP + cols, mask=cols < N, other=0) != 0
        s = tl.load(S + rows[:, None] * s_sm + cols[None, :], mask=ok, other=0.0)
        acc = tl.zeros([BM, BN], tl.float32)
        for k in tl.static_range(K):
            w = tl.load(OMEGA + k)
            g_re = tl.load(GRE + rows * K + k, mask=rows < M, other=0.0)
            g_im = tl.load(GIM + rows * K + k, mask=rows < M, other=0.0)
            ws = s * w
            acc += (_cos(ws) * g_im[:, None] - _sin(ws) * g_re[:, None]) * w
        tl.store(GS + rows[:, None] * s_gm + cols[None, :], tl.where(keep[None, :], acc, 0.0), mask=ok)


ECF_BLOCK = (4, 512)     # the tile of the forward of ecf (the sums of one block of columns add up after it)
ECF_GRAD_BLOCK = (1, 1024)   # the tile of its backward


class ECF(torch.autograd.Function):
    """(sum over the kept n of cos(s[:, n] w), of sin(s[:, n] w)), each [M, K], for s [M, N], the knots w [K] and the
    kept columns `keep` [N]."""

    @staticmethod
    def forward(ctx, s, omega, keep):
        s, omega = s.contiguous(), omega.contiguous()
        keep = keep.to(torch.int8).contiguous()
        M, N = s.shape
        K = omega.shape[0]
        BM, BN = ECF_BLOCK
        parts = torch.empty(2, triton.cdiv(N, BN), M, K, device=s.device, dtype=torch.float32)
        _ecf_fwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](s, omega, keep, parts[0], parts[1], M, N, s.stride(0),
                                                            K=K, BM=BM, BN=BN, num_warps=4)
        ctx.save_for_backward(s, omega, keep)
        re, im = parts.sum(dim=1).unbind(0)
        return re, im

    @staticmethod
    def backward(ctx, g_re, g_im):
        s, omega, keep = ctx.saved_tensors
        M, N = s.shape
        K = omega.shape[0]
        grad = torch.empty_like(s)
        BM, BN = ECF_GRAD_BLOCK
        _ecf_bwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](s, omega, keep, g_re.contiguous(), g_im.contiguous(), grad,
                                                          M, N, s.stride(0), grad.stride(0), K=K, BM=BM, BN=BN,
                                                          num_warps=4)
        return grad, None, None


def ecf(s, omega, keep=None):
    """The sums of SIGReg: (sum over the kept n of cos(s w), sum over the kept n of sin(s w)), each [M, K]. keep [N]:
    the kept columns of s (None: all)."""
    if keep is None:
        keep = torch.ones(s.shape[1], dtype=torch.bool, device=s.device)
    return ECF.apply(s, omega, keep)
