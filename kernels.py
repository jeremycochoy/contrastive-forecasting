"""Fused GPU kernels of a training step (#513): the latent losses and the time attention of the Timestral blocks.

The kernels give the numbers of their twins in torch to the rounding (the order of the sums changes), except the float16
products of series_lse. They also keep the memory of a step small.

- series_lse: the log sum exp of the series negatives (loss.xs_lse) in one read of the keys, as a flash attention.
  loss.xs_lse writes and reads a Gram matrix of [B, 8, T - 1, T] values for each chunk of 8 rows, 3 times (the
  forward, the forward again under the gradient checkpoint, the backward). The kernel keeps each tile of the Gram
  matrix in the registers. Its forward also gives the softmax mean of the keys, thus the backward is a product. It
  reads the real anchors and the real keys only. Its products are float16 (SERIES_DTYPE).
- ecf: the sums of cos(s w) and sin(s w) of SIGReg (loss.sigreg) without the [M, N, 17] tensor of loss.sigreg. The
  knots w are the multiples of one step. Thus one cosine and one sine for each value give those of the 17 knots.
- attention: the time attention (scaled_dot_product_attention with context_mask or dhf_mask of timestral_blocks.py). The
  kept keys of a token are 1 or 2 intervals (Intervals), thus the kernels read no key that the mask drops, and they need
  no mask of [N, S, S] values. The products have the dtype of the layers: bf16 in a training. A head size of 16 or 128
  runs one program for each head (_attn_fwd). The head sizes HEADS_SIZES (24: 8 heads at width 192, the runs from
  cf#513 on, and 32: 8 heads at width 256) run one program for a tile of tokens and a group of heads (_heads_fwd): the
  intervals, the key loop and the kept keys serve all the heads of the group. The head size 64 (8 heads at width 512)
  runs its own kernels (_head64_fwd): one program for a tile of tokens and one head, and its warps share 2D tiles of
  64 values. The kernels of all heads also have the dropout of the weights, with the mask of a counter-based random
  number (_heads_keep): the backward draws the mask of the forward again.

The kernels need a CUDA tensor and Triton. On the CPU, the torch code runs.
"""
import math
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:   # no Triton: the torch code runs
    triton = None

INTERPRET = triton is not None and os.environ.get("TRITON_INTERPRET") == "1"   # the CPU interpreter of Triton (tests)

if INTERPRET:   # it has no libdevice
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

BH = 64                   # the latent dimensions of one tile of series_lse
MAX_CHUNKS = 8            # series_lse: latents of up to 8 x 64 = 512 dimensions
SERIES_BLOCK = (32, 64)   # the anchors and the keys of one tile of series_lse
KEY_TILE = 60000          # the largest tile of keys of series_lse, in bytes: a GPU has 99 KB of shared memory for it
KEY_PART = 65536          # the keys of one pass of series_lse: at width 320, they are 42 MB, less than the L2 cache
# The products of series_lse on the tensor cores. float16 keeps 10 bits of each float32 value, as TF32 does, and a
# GeForce GPU makes 2 times as many float16 products a second. torch.float32 gives the float32 products of torch.
SERIES_DTYPE = torch.float16
NONE = -1.0e30            # the score of a dropped key: its weight exp(NONE - m) is 0 next to each kept key


def available(*tensors):
    """True when the kernels can run on these tensors: CUDA float32 tensors, and Triton. Its interpreter also takes the
    tensors of the CPU."""
    return triton is not None and all((t.is_cuda or INTERPRET) and t.dtype == torch.float32 for t in tensors)


# ----------------------------------------------------------------------------- the series negatives

if triton is not None:
    @triton.jit
    def _series(Q, PLACE, N_Q, K, FIRST, M, Z, A, inv_tau, n_b, n_t, H, k_from, k_to, s_qb, s_qt, s_m, s_a,
                NONE: tl.constexpr, NH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr):
        """BM real anchors against the real keys k_from .. k_to - 1 of the other rows. K holds the real keys only, row
        after row: FIRST_b is the place of the first key of row b. The state of an anchor: m, its largest score q . k
        / tau, then the sums z of exp(score - m) and a of exp(score - m) k. The program adds its keys to the state. NH
        chunks of BH dimensions."""
        n_q, end = tl.load(N_Q), tl.minimum(tl.load(FIRST + n_b), k_to)
        if tl.program_id(0) * BM >= n_q:
            return
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        ok = rows < n_q
        place = tl.load(PLACE + rows, mask=ok, other=0)           # the anchor (b, t): b * n_t + t
        b, t = place // n_t, place % n_t
        own0, own1 = tl.load(FIRST + b), tl.load(FIRST + b + 1)   # the keys of its own row
        lo, hi = tl.min(own0), tl.max(own1)
        m = tl.load(M + place * s_m, mask=ok, other=NONE)
        z = tl.load(Z + place * s_m, mask=ok, other=0.0)
        q, a = (), ()
        for j in tl.static_range(NH):
            h = j * BH + tl.arange(0, BH)
            kept = ok[:, None] & (h[None, :] < H)
            q += (tl.load(Q + (b * s_qb + t * s_qt)[:, None] + h[None, :], mask=kept, other=0.0).to(K.type.element_ty),)
            a += (tl.load(A + place[:, None] * s_a + h[None, :], mask=kept, other=0.0),)
        for start in range(k_from, end, BN):
            keys = start + tl.arange(0, BN)
            s, k = tl.zeros([BM, BN], tl.float32), ()
            for j in tl.static_range(NH):
                k += (tl.load(K + (keys * NH * BH + j * BH)[:, None] + tl.arange(0, BH)[None, :],
                              mask=keys[:, None] < end, other=0.0),)
                s += tl.dot(q[j], tl.trans(k[j]), out_dtype=K.type.element_ty, input_precision="ieee").to(tl.float32)
            s = s * inv_tau
            if (start < hi) & (start + BN > lo):
                s = tl.where((keys[None, :] >= own0[:, None]) & (keys[None, :] < own1[:, None]), NONE, s)
            if start + BN > end:
                s = tl.where(keys[None, :] < end, s, NONE)
            m_new = tl.maximum(m, tl.max(s, 1))
            alpha = _exp(m - m_new)
            p = _exp(s - m_new[:, None])
            z = z * alpha + tl.sum(p, 1)
            m = m_new
            p = p.to(K.type.element_ty)
            a_new = ()
            for j in tl.static_range(NH):
                a_new += (a[j] * alpha[:, None]
                          + tl.dot(p, k[j], out_dtype=K.type.element_ty, input_precision="ieee").to(tl.float32),)
            a = a_new
        tl.store(M + place * s_m, m, mask=ok)
        tl.store(Z + place * s_m, z, mask=ok)
        for j in tl.static_range(NH):
            h = j * BH + tl.arange(0, BH)
            tl.store(A + place[:, None] * s_a + h[None, :], a[j], mask=ok[:, None] & (h[None, :] < H))


def real_first(pad):
    """The places of the real patches of ``pad`` in its flat list, in their order, then those of the padding. The count
    of the real patches stays on the GPU, thus no step waits for it."""
    return torch.argsort(pad.reshape(-1), stable=True)


def series_lse_forward(anchor, key, pad, tau):
    """(lse [B, Ta, C], the softmax mean of the keys [B, Ta, C, H]) of loss.xs_lse: for each real anchor (b, t, c),
    over each real key (b', l, c) of the same channel with b' != b. An anchor of the padding, or with no key: -inf
    and 0."""
    B, Ta, C, H = anchor.shape
    T, NH, (BM, BN) = key.shape[1], triton.cdiv(H, BH), SERIES_BLOCK
    if NH > MAX_CHUNKS:
        raise ValueError(f"series_lse: latents of at most {BH * MAX_CHUNKS} dimensions, not {H}")
    while BN * NH * BH * SERIES_DTYPE.itemsize > KEY_TILE:
        BN //= 2
    if anchor.stride(-1) != 1:
        anchor = anchor.contiguous()
    m, z, a = anchor.new_full((B, Ta, C), NONE), anchor.new_zeros(B, Ta, C), anchor.new_zeros(B, Ta, C, H)
    for c in range(C):
        q, pad_c = anchor[:, :, c], pad[:, :, c]
        k = key[:, :, c].reshape(B * T, H).to(SERIES_DTYPE)[real_first(pad_c)]
        k = F.pad(k, (0, NH * BH - H))
        first = F.pad((~pad_c).sum(1).cumsum(0), (1, 0)).int()
        place, n_q = real_first(pad_c[:, :Ta]).int(), (~pad_c[:, :Ta]).sum().int()
        for start in range(0, B * T, KEY_PART):
            _series[(triton.cdiv(B * Ta, BM),)](
                q, place, n_q, k, first, m[:, :, c], z[:, :, c], a[:, :, c], 1.0 / tau, B, Ta, H, start,
                start + KEY_PART, q.stride(0), q.stride(1), C, C * H, NONE=NONE, NH=NH, BM=BM, BN=BN, BH=BH,
                num_warps=4, num_stages=1)
    some = m > NONE / 2
    mean = a.mul_(torch.where(some, 1 / z, torch.zeros_like(z)).unsqueeze(-1))
    return torch.where(some, m + z.log(), float("-inf")), mean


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
    """loss.xs_lse with no Gram matrix in memory: [B, Ta, C]."""
    if key.requires_grad:
        raise ValueError("series_lse: the keys take no gradient (the teacher latents)")
    return SeriesLSE.apply(anchor, key, pad, tau)


# ----------------------------------------------------------------------------- the sums of SIGReg

if triton is not None:
    @triton.jit
    def _ecf_fwd(S, KEEP, RE, IM, step, M, N, s_sm, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        """Program (m block, n block): for the knots w = step, 2 step .. K step, the sums over the kept n of the block
        of cos(s[m, n] w) and sin(s[m, n] w), in RE and IM [n blocks, M, K]. The cosine and the sine of the angle of a
        knot come from those of the knot before it and of the angle s step (the sum of 2 angles)."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        nb = tl.program_id(1)
        cols = nb * BN + tl.arange(0, BN)
        ok = (rows[:, None] < M) & (cols[None, :] < N)
        ok = ok & (tl.load(KEEP + cols, mask=cols < N, other=0) != 0)[None, :]
        angle = tl.load(S + rows[:, None] * s_sm + cols[None, :], mask=ok, other=0.0) * step
        cos1, sin1 = tl.where(ok, _cos(angle), 0.0), tl.where(ok, _sin(angle), 0.0)   # a dropped n: 0 at each knot
        cos, sin = cos1, sin1
        out = nb * M * K + rows * K
        for k in tl.static_range(K):
            tl.store(RE + out + k, tl.sum(cos, 1), mask=rows < M)
            tl.store(IM + out + k, tl.sum(sin, 1), mask=rows < M)
            cos, sin = cos * cos1 - sin * sin1, sin * cos1 + cos * sin1

    @triton.jit
    def _ecf_bwd(S, KEEP, GRE, GIM, GS, step, M, N, s_sm, s_gm, K: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr):
        """The gradient of the sums to s: for a kept n, the sum over the knots of cos(s w) g_im[m, k] - sin(s w)
        g_re[m, k], else 0. GRE and GIM hold the gradients times w."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        ok = (rows[:, None] < M) & (cols[None, :] < N)
        keep = tl.load(KEEP + cols, mask=cols < N, other=0) != 0
        angle = tl.load(S + rows[:, None] * s_sm + cols[None, :], mask=ok, other=0.0) * step
        cos1, sin1 = _cos(angle), _sin(angle)
        cos, sin = cos1, sin1
        acc = tl.zeros([BM, BN], tl.float32)
        for k in tl.static_range(K):
            g_re = tl.load(GRE + rows * K + k, mask=rows < M, other=0.0)
            g_im = tl.load(GIM + rows * K + k, mask=rows < M, other=0.0)
            acc += cos * g_im[:, None] - sin * g_re[:, None]
            cos, sin = cos * cos1 - sin * sin1, sin * cos1 + cos * sin1
        tl.store(GS + rows[:, None] * s_gm + cols[None, :], tl.where(keep[None, :], acc, 0.0), mask=ok)


ECF_BLOCK = (4, 512)     # the tile of the forward of ecf (the sums of one block of columns add up after it)
ECF_GRAD_BLOCK = (1, 1024)   # the tile of its backward


class ECF(torch.autograd.Function):
    """(sum over the kept n of cos(s[:, n] w), of sin(s[:, n] w)), each [M, 2 K + 1], for s [M, N], the knots w = -K step
    .. K step and the kept columns `keep` [N]. The kernels compute the knots above 0. A knot -w has the cosine of w and
    minus its sine, and the knot 0 has the cosine 1 and the sine 0."""

    @staticmethod
    def forward(ctx, s, step, K, keep):
        s, keep = s.contiguous(), keep.to(torch.int8).contiguous()
        (M, N), (BM, BN) = s.shape, ECF_BLOCK
        parts = torch.empty(2, triton.cdiv(N, BN), M, K, device=s.device, dtype=torch.float32)
        _ecf_fwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](s, keep, parts[0], parts[1], step, M, N, s.stride(0), K=K,
                                                            BM=BM, BN=BN, num_warps=4)
        ctx.save_for_backward(s, keep)
        ctx.step, ctx.K = step, K
        re, im = parts.sum(dim=1).unbind(0)
        count = keep.sum().to(s.dtype).expand(M, 1)
        return torch.cat([re.flip(1), count, re], 1), torch.cat([-im.flip(1), torch.zeros_like(count), im], 1)

    @staticmethod
    def backward(ctx, g_re, g_im):
        s, keep = ctx.saved_tensors
        (M, N), (BM, BN), K = s.shape, ECF_GRAD_BLOCK, ctx.K
        w = ctx.step * torch.arange(1, K + 1, device=s.device, dtype=s.dtype)
        g_re = (g_re[:, K + 1:] + g_re[:, :K].flip(1)) * w
        g_im = (g_im[:, K + 1:] - g_im[:, :K].flip(1)) * w
        grad = torch.empty_like(s)
        _ecf_bwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](s, keep, g_re, g_im, grad, ctx.step, M, N, s.stride(0),
                                                          grad.stride(0), K=K, BM=BM, BN=BN, num_warps=4)
        return grad, None, None, None


def ecf(s, step, knots, keep=None):
    """The sums of SIGReg: (sum over the kept n of cos(s w), sum over the kept n of sin(s w)), each [M, knots], for an
    odd count of knots w with the distance ``step``, the middle one at 0. keep [N]: the kept columns of s (None: all)."""
    if knots % 2 == 0:
        raise ValueError(f"ecf: an odd count of knots, with the middle one at 0, not {knots}")
    if keep is None:
        keep = torch.ones(s.shape[1], dtype=torch.bool, device=s.device)
    return ECF.apply(s, step, knots // 2, keep)


# ----------------------------------------------------------------------------- the time attention

if triton is not None:
    @triton.jit
    def _tile(P, at, ok, D: tl.constexpr):
        """The vectors of D values at the places `at` of P."""
        return tl.load(P + (at * D)[:, None] + tl.arange(0, D)[None, :], mask=ok[:, None], other=0.0)

    @triton.jit
    def _interval(START, FIRST, C_END, n, i, ok, S, own: tl.constexpr):
        """(lo, hi): the tokens i of row n read the keys lo .. hi - 1. own: the keys of their own stream, else those of
        the context stream before their block (timestral_blocks.Intervals)."""
        if own:
            return tl.load(START + n * S + i, mask=ok, other=S), tl.where(ok, i + 1, 0)
        return tl.load(FIRST + n) + tl.zeros_like(i), tl.load(C_END + n * S + i, mask=ok, other=0)

    @triton.jit
    def _scores(q, k, i_lo, i_hi, j, scale):
        """(the scores of the tokens of q for the keys j, the kept keys)."""
        kept = (j[None, :] >= i_lo[:, None]) & (j[None, :] < i_hi[:, None])
        return tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * scale, kept

    @triton.jit
    def _attn_fwd(Q, K, V, START, FIRST, C_END, O, LSE, scale, skip, S, NONE: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        """BM tokens i of row n, head h, from the token `skip` on: their output, and the log of the sum of their
        weights. The state of a token: m, its largest score, then the sums z of exp(score - m) and o of exp(score - m)
        v."""
        n, h = tl.program_id(1), tl.program_id(2)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = (n * (S - skip) + rows) * H + h
        q = _tile(Q, at, ok, D)
        m = tl.full([BM], NONE, tl.float32)
        z = tl.zeros([BM], tl.float32)
        o = tl.zeros([BM, D], tl.float32)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            for j0 in range(tl.min(lo), tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                k, v = _tile(K, (n * S + j) * H + h, j < S, D), _tile(V, (n * S + j) * H + h, j < S, D)
                s, kept = _scores(q, k, lo, hi, j, scale)
                s = tl.where(kept, s, NONE)
                m_new = tl.maximum(m, tl.max(s, 1))
                alpha = _exp(m - m_new)
                p = _exp(s - m_new[:, None])
                z = z * alpha + tl.sum(p, 1)
                o = o * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32, input_precision="ieee")
                m = m_new
        tl.store(LSE + at, m + _log(z), mask=ok)
        tl.store(O + (at * D)[:, None] + tl.arange(0, D)[None, :], (o / z[:, None]).to(O.type.element_ty),
                 mask=ok[:, None])

    @triton.jit
    def _attn_dq(Q, K, V, START, FIRST, C_END, O, LSE, DO, DELTA, DQ, scale, skip, S, H: tl.constexpr, D: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
        """The gradient of the tokens of _attn_fwd, and DELTA, the product of the output of a token and of its
        gradient."""
        n, h = tl.program_id(1), tl.program_id(2)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = (n * (S - skip) + rows) * H + h
        q, do = _tile(Q, at, ok, D), _tile(DO, at, ok, D)
        delta = tl.sum(_tile(O, at, ok, D).to(tl.float32) * do.to(tl.float32), 1)
        tl.store(DELTA + at, delta, mask=ok)
        lse = tl.load(LSE + at, mask=ok, other=0.0)
        dq = tl.zeros([BM, D], tl.float32)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            for j0 in range(tl.min(lo), tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                k, v = _tile(K, (n * S + j) * H + h, j < S, D), _tile(V, (n * S + j) * H + h, j < S, D)
                s, kept = _scores(q, k, lo, hi, j, scale)
                p = tl.where(kept, _exp(s - lse[:, None]), 0.0)
                ds = p * (tl.dot(do, tl.trans(v), out_dtype=tl.float32, input_precision="ieee") - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DQ + (at * D)[:, None] + tl.arange(0, D)[None, :], (dq * scale).to(DQ.type.element_ty),
                 mask=ok[:, None])

    @triton.jit
    def _attn_dkdv(Q, K, V, START, FIRST, C_END, REACH, LSE, DO, DELTA, DK, DV, scale, skip, T, S, H: tl.constexpr,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        """The gradient of BN keys j of row n, head h, and of their values, from the tokens that read them. A context
        key has the context tokens from itself on, and the query tokens after it. A query key has the query tokens of
        its block. A key of the left padding has its own token only."""
        n, h, j0 = tl.program_id(1), tl.program_id(2), tl.program_id(0) * BN
        j = j0 + tl.arange(0, BN)
        ok, at = j < S, (n * S + j) * H + h
        k, v = _tile(K, at, ok, D), _tile(V, at, ok, D)
        dk, dv = tl.zeros([BN, D], tl.float32), tl.zeros([BN, D], tl.float32)
        padding = j0 + BN <= tl.load(FIRST + n)
        context_end = tl.where(padding, j0 + BN, tl.where(j0 + BN <= T, T, S))
        for own in tl.static_range(2):
            if own:
                i_from = tl.maximum(j0, skip)
                i_to = tl.minimum(tl.where(j0 < T, context_end, j0 + BN + tl.load(REACH) - 1), S)
            else:
                i_from = tl.where(padding, S, T + j0)
                i_to = S
            for i0 in range(i_from, i_to, BM):
                i = i0 + tl.arange(0, BM)
                i_ok, i_at = i < S, (n * (S - skip) + i - skip) * H + h
                q, do = _tile(Q, i_at, i_ok, D), _tile(DO, i_at, i_ok, D)
                lo, hi = _interval(START, FIRST, C_END, n, i, i_ok, S, own)
                s, kept = _scores(q, k, lo, hi, j, scale)
                p = tl.where(kept, _exp(s - tl.load(LSE + i_at, mask=i_ok, other=0.0)[:, None]), 0.0)
                ds = p * (tl.dot(do, tl.trans(v), out_dtype=tl.float32, input_precision="ieee")
                          - tl.load(DELTA + i_at, mask=i_ok, other=0.0)[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q, out_dtype=tl.float32, input_precision="ieee")
                dv += tl.dot(tl.trans(p.to(q.dtype)), do, out_dtype=tl.float32, input_precision="ieee")
        place = (at * D)[:, None] + tl.arange(0, D)[None, :]
        tl.store(DK + place, (dk * scale).to(DK.type.element_ty), mask=ok[:, None])
        tl.store(DV + place, dv.to(DV.type.element_ty), mask=ok[:, None])

    # The kernels of all heads (HEADS_SIZES). A program holds the G heads h0 .. h0 + G - 1 of its tokens or keys, as the
    # batch axis of 3D tiles [G, tokens, DP]: Triton gives each warp its own heads, and the intervals, the key loop and
    # the kept keys serve the G heads. The tensor cores need a side of a power of 2 of at least 16. Thus each head
    # has DP values in the registers: D values, then DP - D lanes at 0 that read no memory. The scores are in base 2
    # (score x log2(e), the scale c), thus exp2 gives each weight, and LSE holds the log in base 2 of the sum of the
    # weights. With EDGES, a tile of keys that each token of the tile reads (most tiles of a causal mask) skips the
    # mask of the kept keys. With DROP, the dropout drops weights at random (_heads_keep): the forward and the 2
    # backward kernels draw the same mask from the seed SEED.

    @triton.jit
    def _heads_at(token, h0, H: tl.constexpr, G: tl.constexpr):
        """[G, tokens]: the places of the G heads h0 .. h0 + G - 1 of the tokens `token` in a tensor [.., H, D]."""
        return token[None, :] * H + h0 + tl.arange(0, G)[:, None]

    @triton.jit
    def _heads_tile(P, at, ok, D: tl.constexpr, DP: tl.constexpr):
        """The vectors of D values at the places `at` [G, tokens] of P: [G, tokens, DP]."""
        d = tl.arange(0, DP)
        return tl.load(P + (at * D)[:, :, None] + d[None, None, :], mask=ok[None, :, None] & (d[None, None, :] < D),
                       other=0.0)

    @triton.jit
    def _heads_store(P, at, ok, x, D: tl.constexpr, DP: tl.constexpr):
        """Write the first D values of each vector of x [G, tokens, DP] to the places `at` [G, tokens] of P."""
        d = tl.arange(0, DP)
        tl.store(P + (at * D)[:, :, None] + d[None, None, :], x.to(P.type.element_ty),
                 mask=ok[None, :, None] & (d[None, None, :] < D))

    @triton.jit
    def _kept(j, lo, hi):
        """[1, tokens, keys]: the keys j that the tokens (lo, hi) read."""
        return ((j[None, :] >= lo[:, None]) & (j[None, :] < hi[:, None]))[None, :, :]

    @triton.jit
    def _heads_keep(seed, n, h0, i, j0, threshold, H: tl.constexpr, G: tl.constexpr, BN: tl.constexpr):
        """[G, tokens, BN]: the weights that the dropout keeps, for the G heads h0 .. h0 + G - 1 of row n, the tokens i
        and the keys j0 .. j0 + BN - 1, j0 a multiple of 8. The Philox call of (the group of 8 keys, the token, the row
        and the head) gives 4 random numbers of 32 bits, thus 8 halves of 16 bits: key j gets half j % 2 of number
        2 ((j // 2) % 2) + (j // 4) % 2. A weight is kept when its half is below ``threshold``. The mask does not
        depend on the tiles of a kernel."""
        group = j0 // 8 + tl.arange(0, BN // 8)
        head = (n * H + h0 + tl.arange(0, G))[:, None, None]
        r0, r1, r2, r3 = tl.philox(seed, group[None, None, :], i[None, :, None], head, 0)
        r = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), [G, i.shape[0], BN // 2])
        return tl.reshape(tl.join(r & 0xFFFF, r >> 16), [G, i.shape[0], BN]) < threshold

    @triton.jit
    def _heads_fwd(Q, K, V, START, FIRST, C_END, O, LSE, c, skip, S, SEED, threshold, inv_keep, NONE: tl.constexpr,
                   H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
                   BN: tl.constexpr, EDGES: tl.constexpr, DROP: tl.constexpr):
        """_attn_fwd for the G heads of program axis 2: BM tokens i of row n. With DROP, the sums z of the softmax
        add all the weights, and the output adds the kept weights only, times ``inv_keep``. The key tiles then start
        at a multiple of 8 (_heads_keep)."""
        n, h0 = tl.program_id(1), tl.program_id(2) * G
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = _heads_at(n * (S - skip) + rows, h0, H, G)
        q = _heads_tile(Q, at, ok, D, DP)
        m = tl.full([G, BM], NONE, tl.float32)
        z = tl.zeros([G, BM], tl.float32)
        o = tl.zeros([G, BM, DP], tl.float32)
        if DROP:
            seed = tl.load(SEED)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            lo_max, hi_min = tl.max(lo), tl.min(hi)
            j_from = tl.min(lo) // 8 * 8 if DROP else tl.min(lo)
            for j0 in range(j_from, tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                key = _heads_at(n * S + j, h0, H, G)
                k, v = _heads_tile(K, key, j < S, D, DP), _heads_tile(V, key, j < S, D, DP)
                s = tl.dot(q, tl.permute(k, (0, 2, 1)), out_dtype=tl.float32, input_precision="ieee") * c
                if (j0 < lo_max) | (j0 + BN > hi_min) | (not EDGES):
                    s = tl.where(_kept(j, lo, hi), s, NONE)
                m_new = tl.maximum(m, tl.max(s, 2))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(s - m_new[:, :, None])
                z = z * alpha + tl.sum(p, 2)
                if DROP:
                    p = tl.where(_heads_keep(seed, n, h0, i, j0, threshold, H, G, BN), p, 0.0)
                o = o * alpha[:, :, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32, input_precision="ieee")
                m = m_new
        tl.store(LSE + at, m + tl.log2(z), mask=ok[None, :])
        if DROP:
            _heads_store(O, at, ok, o * (inv_keep / z)[:, :, None], D, DP)
        else:
            _heads_store(O, at, ok, o / z[:, :, None], D, DP)

    @triton.jit
    def _heads_dq(Q, K, V, START, FIRST, C_END, O, LSE, DO, DELTA, DQ, scale, c, skip, S, SEED, threshold, inv_keep,
                  H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
                  BN: tl.constexpr, EDGES: tl.constexpr, DROP: tl.constexpr):
        """_attn_dq for the G heads of program axis 2. With DROP, the gradient of a weight is that of its kept value:
        the product of the gradient of the output and of the value of its key, times ``inv_keep``, or 0."""
        n, h0 = tl.program_id(1), tl.program_id(2) * G
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = _heads_at(n * (S - skip) + rows, h0, H, G)
        q, do = _heads_tile(Q, at, ok, D, DP), _heads_tile(DO, at, ok, D, DP)
        delta = tl.sum(_heads_tile(O, at, ok, D, DP).to(tl.float32) * do.to(tl.float32), 2)
        tl.store(DELTA + at, delta, mask=ok[None, :])
        lse = tl.load(LSE + at, mask=ok[None, :], other=0.0)
        dq = tl.zeros([G, BM, DP], tl.float32)
        if DROP:
            seed = tl.load(SEED)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            lo_max, hi_min = tl.max(lo), tl.min(hi)
            j_from = tl.min(lo) // 8 * 8 if DROP else tl.min(lo)
            for j0 in range(j_from, tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                key = _heads_at(n * S + j, h0, H, G)
                k, v = _heads_tile(K, key, j < S, D, DP), _heads_tile(V, key, j < S, D, DP)
                s = tl.dot(q, tl.permute(k, (0, 2, 1)), out_dtype=tl.float32, input_precision="ieee") * c
                p = tl.exp2(s - lse[:, :, None])
                if (j0 < lo_max) | (j0 + BN > hi_min) | (not EDGES):
                    p = tl.where(_kept(j, lo, hi), p, 0.0)
                dp = tl.dot(do, tl.permute(v, (0, 2, 1)), out_dtype=tl.float32, input_precision="ieee")
                if DROP:
                    dp = tl.where(_heads_keep(seed, n, h0, i, j0, threshold, H, G, BN), dp * inv_keep, 0.0)
                ds = p * (dp - delta[:, :, None])
                dq += tl.dot(ds.to(k.dtype), k, out_dtype=tl.float32, input_precision="ieee")
        _heads_store(DQ, at, ok, dq * scale, D, DP)

    @triton.jit
    def _heads_dkdv(Q, K, V, START, FIRST, C_END, REACH, LSE, DO, DELTA, DK, DV, scale, c, skip, T, S, SEED,
                    threshold, inv_keep, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, G: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, EDGES: tl.constexpr, DROP: tl.constexpr):
        """_attn_dkdv for the G heads of program axis 2: BN keys j of row n. With DROP, dV adds the kept weights only,
        and the gradient of a weight is that of _heads_dq."""
        n, h0, j0 = tl.program_id(1), tl.program_id(2) * G, tl.program_id(0) * BN
        j = j0 + tl.arange(0, BN)
        ok, key = j < S, _heads_at(n * S + j, h0, H, G)
        k, v = _heads_tile(K, key, ok, D, DP), _heads_tile(V, key, ok, D, DP)
        dk, dv = tl.zeros([G, BN, DP], tl.float32), tl.zeros([G, BN, DP], tl.float32)
        if DROP:
            seed = tl.load(SEED)
        padding = j0 + BN <= tl.load(FIRST + n)
        context_end = tl.where(padding, j0 + BN, tl.where(j0 + BN <= T, T, S))
        for own in tl.static_range(2):
            if own:
                i_from = tl.maximum(j0, skip)
                i_to = tl.minimum(tl.where(j0 < T, context_end, j0 + BN + tl.load(REACH) - 1), S)
            else:
                i_from = tl.where(padding, S, T + j0)
                i_to = S
            for i0 in range(i_from, i_to, BM):
                i = i0 + tl.arange(0, BM)
                i_ok = i < S
                at = _heads_at(n * (S - skip) + i - skip, h0, H, G)
                lo, hi = _interval(START, FIRST, C_END, n, i, i_ok, S, own)
                q, do = _heads_tile(Q, at, i_ok, D, DP), _heads_tile(DO, at, i_ok, D, DP)
                lse = tl.load(LSE + at, mask=i_ok[None, :], other=0.0)
                delta = tl.load(DELTA + at, mask=i_ok[None, :], other=0.0)
                s = tl.dot(q, tl.permute(k, (0, 2, 1)), out_dtype=tl.float32, input_precision="ieee") * c
                p = tl.exp2(s - lse[:, :, None])
                if (j0 < tl.max(lo)) | (j0 + BN > tl.min(hi)) | (not EDGES):
                    p = tl.where(_kept(j, lo, hi), p, 0.0)
                dp = tl.dot(do, tl.permute(v, (0, 2, 1)), out_dtype=tl.float32, input_precision="ieee")
                kept_p = p
                if DROP:
                    keep = _heads_keep(seed, n, h0, i, j0, threshold, H, G, BN)
                    kept_p = tl.where(keep, p, 0.0)
                    dp = tl.where(keep, dp * inv_keep, 0.0)
                ds = p * (dp - delta[:, :, None])
                dk += tl.dot(tl.permute(ds.to(q.dtype), (0, 2, 1)), q, out_dtype=tl.float32, input_precision="ieee")
                dv += tl.dot(tl.permute(kept_p.to(q.dtype), (0, 2, 1)), do, out_dtype=tl.float32,
                             input_precision="ieee")
        _heads_store(DK, key, ok, dk * scale, D, DP)
        _heads_store(DV, key, ok, dv * inv_keep if DROP else dv, D, DP)

    # The kernels of the head size 64. A program holds one head of its tokens or keys in 2D tiles [tokens, 64], and
    # all its warps share the tiles of that head. The scores are in base 2, and the mask of the kept keys is on the
    # edge tiles only (EDGES), as in the kernels of all heads. _head64_dkdv holds the transposed tiles [keys, tokens]:
    # its products then need no transposed weights.

    @triton.jit
    def _kept2(j, lo, hi):
        """[tokens, keys]: the keys j that the tokens (lo, hi) read."""
        return (j[None, :] >= lo[:, None]) & (j[None, :] < hi[:, None])

    @triton.jit
    def _head64_fwd(Q, K, V, START, FIRST, C_END, O, LSE, c, skip, S, NONE: tl.constexpr, H: tl.constexpr,
                    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EDGES: tl.constexpr):
        """_attn_fwd in base 2 for the head of program axis 2: BM tokens i of row n."""
        n, h = tl.program_id(1), tl.program_id(2)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = (n * (S - skip) + rows) * H + h
        q = _tile(Q, at, ok, D)
        m = tl.full([BM], NONE, tl.float32)
        z = tl.zeros([BM], tl.float32)
        o = tl.zeros([BM, D], tl.float32)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            lo_max, hi_min = tl.max(lo), tl.min(hi)
            for j0 in range(tl.min(lo), tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                key = (n * S + j) * H + h
                k, v = _tile(K, key, j < S, D), _tile(V, key, j < S, D)
                s = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * c
                if (j0 < lo_max) | (j0 + BN > hi_min) | (not EDGES):
                    s = tl.where(_kept2(j, lo, hi), s, NONE)
                m_new = tl.maximum(m, tl.max(s, 1))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(s - m_new[:, None])
                z = z * alpha + tl.sum(p, 1)
                o = o * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32, input_precision="ieee")
                m = m_new
        tl.store(LSE + at, m + tl.log2(z), mask=ok)
        tl.store(O + (at * D)[:, None] + tl.arange(0, D)[None, :], (o / z[:, None]).to(O.type.element_ty),
                 mask=ok[:, None])

    @triton.jit
    def _head64_dq(Q, K, V, START, FIRST, C_END, O, LSE, DO, DELTA, DQ, scale, c, skip, S, H: tl.constexpr,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EDGES: tl.constexpr):
        """_attn_dq in base 2 for the head of program axis 2."""
        n, h = tl.program_id(1), tl.program_id(2)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        i, ok = skip + rows, rows < S - skip
        at = (n * (S - skip) + rows) * H + h
        q, do = _tile(Q, at, ok, D), _tile(DO, at, ok, D)
        delta = tl.sum(_tile(O, at, ok, D).to(tl.float32) * do.to(tl.float32), 1)
        tl.store(DELTA + at, delta, mask=ok)
        lse = tl.load(LSE + at, mask=ok, other=0.0)
        dq = tl.zeros([BM, D], tl.float32)
        for own in tl.static_range(2):
            lo, hi = _interval(START, FIRST, C_END, n, i, ok, S, own)
            lo_max, hi_min = tl.max(lo), tl.min(hi)
            for j0 in range(tl.min(lo), tl.max(hi), BN):
                j = j0 + tl.arange(0, BN)
                key = (n * S + j) * H + h
                k, v = _tile(K, key, j < S, D), _tile(V, key, j < S, D)
                s = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * c
                p = tl.exp2(s - lse[:, None])
                if (j0 < lo_max) | (j0 + BN > hi_min) | (not EDGES):
                    p = tl.where(_kept2(j, lo, hi), p, 0.0)
                dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32, input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DQ + (at * D)[:, None] + tl.arange(0, D)[None, :], (dq * scale).to(DQ.type.element_ty),
                 mask=ok[:, None])

    @triton.jit
    def _head64_dkdv(Q, K, V, START, FIRST, C_END, REACH, LSE, DO, DELTA, DK, DV, scale, c, skip, T, S,
                     H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EDGES: tl.constexpr):
        """_attn_dkdv in base 2 for the head of program axis 2: BN keys j of row n."""
        n, h, j0 = tl.program_id(1), tl.program_id(2), tl.program_id(0) * BN
        j = j0 + tl.arange(0, BN)
        ok, key = j < S, (n * S + j) * H + h
        k, v = _tile(K, key, ok, D), _tile(V, key, ok, D)
        dk, dv = tl.zeros([BN, D], tl.float32), tl.zeros([BN, D], tl.float32)
        padding = j0 + BN <= tl.load(FIRST + n)
        context_end = tl.where(padding, j0 + BN, tl.where(j0 + BN <= T, T, S))
        for own in tl.static_range(2):
            if own:
                i_from = tl.maximum(j0, skip)
                i_to = tl.minimum(tl.where(j0 < T, context_end, j0 + BN + tl.load(REACH) - 1), S)
            else:
                i_from = tl.where(padding, S, T + j0)
                i_to = S
            for i0 in range(i_from, i_to, BM):
                i = i0 + tl.arange(0, BM)
                i_ok = i < S
                at = (n * (S - skip) + i - skip) * H + h
                lo, hi = _interval(START, FIRST, C_END, n, i, i_ok, S, own)
                q, do = _tile(Q, at, i_ok, D), _tile(DO, at, i_ok, D)
                lse = tl.load(LSE + at, mask=i_ok, other=0.0)
                delta = tl.load(DELTA + at, mask=i_ok, other=0.0)
                s = tl.dot(k, tl.trans(q), out_dtype=tl.float32, input_precision="ieee") * c
                p = tl.exp2(s - lse[None, :])
                if (j0 < tl.max(lo)) | (j0 + BN > tl.min(hi)) | (not EDGES):
                    p = tl.where((j[:, None] >= lo[None, :]) & (j[:, None] < hi[None, :]), p, 0.0)
                dp = tl.dot(v, tl.trans(do), out_dtype=tl.float32, input_precision="ieee")
                ds = p * (dp - delta[None, :])
                dv += tl.dot(p.to(do.dtype), do, out_dtype=tl.float32, input_precision="ieee")
                dk += tl.dot(ds.to(q.dtype), q, out_dtype=tl.float32, input_precision="ieee")
        place = (key * D)[:, None] + tl.arange(0, D)[None, :]
        tl.store(DK + place, (dk * scale).to(DK.type.element_ty), mask=ok[:, None])
        tl.store(DV + place, dv.to(DV.type.element_ty), mask=ok[:, None])


ATTENTION_BLOCK = (64, 32)        # the tokens and the keys of one tile of _attn_fwd and _attn_dq
ATTENTION_KEY_BLOCK = (32, 32)    # the same of _attn_dkdv
ATTENTION_HEAD_BYTES = 256        # the largest vector of a head for these tiles: bf16 at head size 128, float32 at 64


def attention_tiles(q):
    """(the tiles of _attn_fwd and _attn_dq, the tiles of _attn_dkdv) for the vectors of q. A vector of more than
    ATTENTION_HEAD_BYTES (float32 at head size 128) halves each side. The larger tiles then need 106,752 to 139,264
    bytes of shared memory, and an RTX 4090 or 5090 has 101,376. The halves need 51,328 to 67,584 bytes, about as
    bf16 at head size 128."""
    if q.shape[-1] * q.element_size() <= ATTENTION_HEAD_BYTES:
        return ATTENTION_BLOCK, ATTENTION_KEY_BLOCK
    return tuple(tuple(side // 2 for side in tile) for tile in (ATTENTION_BLOCK, ATTENTION_KEY_BLOCK))


HEADS_SIZES, HEADS_DP = (24, 32), 32   # the head sizes of the kernels of all heads, and the side of their tiles
# (BM, BN, G, num_warps, num_stages) of _heads_fwd, _heads_dq and _heads_dkdv: the tokens, the keys and the heads of
# a program, G a power of 2. A count of heads that G does not divide runs groups of gcd(H, G) heads. One head in a
# program is correct but slow: one warp then holds the whole tile. 4 heads and 4 warps are the fastest at 8 heads of
# 24 on an RTX 5090 and an RTX 4090 (bench_attention_head24.py, scripts/sigrege01 of the report
# 2026-12-01_timestral_backbone).
HEADS_FWD = (32, 32, 4, 4, 1)
HEADS_DQ = (32, 32, 4, 4, 1)
HEADS_DKDV = (32, 32, 4, 4, 1)
# (BM, BN, num_warps, num_stages) of _head64_fwd, _head64_dq and _head64_dkdv in bf16 or float16: the tokens and the
# keys of a program, which holds one head. The fastest configs of a sweep at 8 heads of 64 on an RTX 4090
# (bench_attention_head64.py, scripts/w256 of the same report). Tiles of 64 tokens and 64 keys are slower
# (sweep_head64_backward.py): with 8 warps, dQ takes 2 times and dK/dV 3 to 5 times longer, and dK/dV spills
# registers with 4 or 8 warps. dV before dK in the loop, or dK and dV in 2 passes, are not faster.
HEAD64_FWD = (64, 32, 4, 3)
HEAD64_DQ = (32, 32, 4, 3)
HEAD64_DKDV = (32, 32, 4, 2)
# The config of the 3 kernels in float32 (the checks of the tests). A float32 tile needs 2 times the shared memory of
# a bf16 tile, thus the configs above do not need to fit float32.
HEAD64_FLOAT32 = (32, 32, 4, 1)
HEADS_EDGES = True    # the mask of the kept keys on the edge tiles only (False: on each tile, for a benchmark)
LOG2E = 1.4426950408889634
DROPOUT_LEVELS = 2 ** 16   # the dropout compares a random number of 16 bits with keep_threshold


def attention_available(device, head, dropout=0.0):
    """True when `attention` can run: a GPU, Triton, and a head size of its kernels: 16 or 128 (_attn_fwd), one of
    HEADS_SIZES (_heads_fwd), or 64 (_head64_fwd). Only the kernels of all heads (HEADS_SIZES) have a dropout."""
    sizes = set(HEADS_SIZES) if dropout else {16, 32, 64, 128, *HEADS_SIZES}
    return triton is not None and (device.type == "cuda" or INTERPRET) and head in sizes


def keep_threshold(p):
    """The dropout p keeps a weight when its random number of 16 bits is below this threshold: (1 - p) 2^16,
    rounded."""
    threshold = round((1 - p) * DROPOUT_LEVELS)
    if not 0 <= p < 1 or threshold == 0:
        raise ValueError(f"kernels.attention: a dropout from 0 to 1 - 2^-17, not {p}")
    return threshold


def keep_probability(p):
    """The probability that the dropout p keeps a weight: 1 - p rounded to a multiple of 2^-16. The kernels divide
    each kept weight by it, thus the mean of the output does not change."""
    return keep_threshold(p) / DROPOUT_LEVELS


def dropout_seed(device):
    """A seed of the dropout of `attention`: an int64 tensor of 1 value from the generator of the device, as the
    dropout of torch. Thus a resume, which sets the state of the generator, draws the same seeds again."""
    return torch.randint(torch.iinfo(torch.int64).max, (1,), device=device)


def dropout_arguments(p, seed, other):
    """(SEED, threshold, inv_keep, DROP) of a kernel of all heads for the dropout p. With no dropout, SEED is the
    tensor ``other``, which the kernel does not read."""
    if not p:
        return other, 0, 1.0, False
    return seed, keep_threshold(p), 1 / keep_probability(p), True


def heads_grid(count, tile, N, H, G):
    """(the grid, the heads of a program) of a kernel of all heads: ``count`` tokens or keys of each row in tiles of
    ``tile``, and groups of gcd(H, G) heads."""
    G = math.gcd(H, G)
    return (triton.cdiv(count, tile), N, H // G), G


def heads_forward(q, k, v, start, first, c_end, scale, config=None, dropout=0.0, seed=None):
    """(o, lse) of attention_op with the kernel of all heads (_heads_fwd): lse in base 2. q [N, R, H, D], k and v
    [N, S, H, D], D one of HEADS_SIZES. ``config``: (BM, BN, G, num_warps, num_stages), None: HEADS_FWD. ``dropout``:
    the dropout of the weights, with the int64 ``seed`` [1] (dropout_seed)."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, G, warps, stages = config or HEADS_FWD
    grid, G = heads_grid(R, BM, N, H, G)
    o, lse = torch.empty((N, R, H, D), device=q.device, dtype=q.dtype), torch.empty((N, R, H), device=q.device)
    *drop, DROP = dropout_arguments(dropout, seed, lse)
    _heads_fwd[grid](q.contiguous(), k.contiguous(), v.contiguous(), start, first, c_end, o, lse, scale * LOG2E, S - R,
                     S, *drop, NONE=NONE, H=H, D=D, DP=HEADS_DP, G=G, BM=BM, BN=BN, EDGES=HEADS_EDGES, DROP=DROP,
                     num_warps=warps, num_stages=stages)
    return o, lse


def heads_dq(q, k, v, start, first, c_end, o, lse, do, scale, config=None, dropout=0.0, seed=None):
    """(dq, delta) of the backward of heads_forward (_heads_dq), on contiguous tensors. delta [N, R, H]: the product of
    the output of a token and of its gradient. ``config``: as in heads_forward, None: HEADS_DQ. ``dropout`` and
    ``seed``: those of the forward."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, G, warps, stages = config or HEADS_DQ
    grid, G = heads_grid(R, BM, N, H, G)
    dq, delta = torch.empty_like(q), torch.empty_like(lse)
    *drop, DROP = dropout_arguments(dropout, seed, lse)
    _heads_dq[grid](q, k, v, start, first, c_end, o, lse, do, delta, dq, scale, scale * LOG2E, S - R, S, *drop, H=H,
                    D=D, DP=HEADS_DP, G=G, BM=BM, BN=BN, EDGES=HEADS_EDGES, DROP=DROP, num_warps=warps,
                    num_stages=stages)
    return dq, delta


def heads_dkdv(q, k, v, start, first, c_end, reach, lse, do, delta, n_ctx, scale, config=None, dropout=0.0,
               seed=None):
    """(dk, dv) of the backward of heads_forward (_heads_dkdv), on contiguous tensors. ``config``: as in
    heads_forward, None: HEADS_DKDV. ``dropout`` and ``seed``: those of the forward."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, G, warps, stages = config or HEADS_DKDV
    grid, G = heads_grid(S, BN, N, H, G)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    *drop, DROP = dropout_arguments(dropout, seed, lse)
    _heads_dkdv[grid](q, k, v, start, first, c_end, reach, lse, do, delta, dk, dv, scale, scale * LOG2E, S - R, n_ctx,
                      S, *drop, H=H, D=D, DP=HEADS_DP, G=G, BM=BM, BN=BN, EDGES=HEADS_EDGES, DROP=DROP,
                      num_warps=warps, num_stages=stages)
    return dk, dv


if triton is not None:
    @triton.jit
    def _heads_keep_mask(SEED, KEEP, threshold, R, S, H: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
                         BN: tl.constexpr):
        """KEEP [N, R, H, S]: the mask of _heads_keep on BM tokens and BN keys of the G heads of program axis 2."""
        n, h0, tiles = tl.program_id(1), tl.program_id(2) * G, tl.cdiv(S, BN)
        rows = (tl.program_id(0) // tiles) * BM + tl.arange(0, BM)
        j0 = (tl.program_id(0) % tiles) * BN
        j = j0 + tl.arange(0, BN)
        keep = _heads_keep(tl.load(SEED), n, h0, S - R + rows, j0, threshold, H, G, BN)
        place = ((n * R + rows)[None, :, None] * H + h0 + tl.arange(0, G)[:, None, None]) * S + j[None, None, :]
        tl.store(KEEP + place, keep.to(tl.int8), mask=(rows < R)[None, :, None] & (j < S)[None, None, :])


def attention_keep(seed, N, R, H, S, p):
    """[N, R, H, S] bool: the weights that the dropout p of `attention` keeps with this seed, for the R tokens S - R
    .. S - 1 of q and the S keys of N rows of H heads, also the keys that the time mask drops."""
    keep = torch.empty((N, R, H, S), dtype=torch.int8, device=seed.device)
    G, BM, BN = math.gcd(H, 4), 32, 32
    _heads_keep_mask[(triton.cdiv(R, BM) * triton.cdiv(S, BN), N, H // G)](seed, keep, keep_threshold(p), R, S, H=H,
                                                                          G=G, BM=BM, BN=BN)
    return keep.bool()


def head64_config(config, dtype):
    """(BM, BN, num_warps, num_stages) of a kernel of the head size 64: ``config`` in bf16 or float16, HEAD64_FLOAT32
    in float32."""
    return HEAD64_FLOAT32 if dtype == torch.float32 else config


def head64_forward(q, k, v, start, first, c_end, scale, config=None):
    """(o, lse) of attention_op with the kernel of the head size 64 (_head64_fwd): lse in base 2. q [N, R, H, 64], k
    and v [N, S, H, 64]. ``config``: (BM, BN, num_warps, num_stages), None: HEAD64_FWD (head64_config)."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, warps, stages = config or head64_config(HEAD64_FWD, q.dtype)
    o, lse = torch.empty((N, R, H, D), device=q.device, dtype=q.dtype), torch.empty((N, R, H), device=q.device)
    _head64_fwd[(triton.cdiv(R, BM), N, H)](q.contiguous(), k.contiguous(), v.contiguous(), start, first, c_end, o,
                                            lse, scale * LOG2E, S - R, S, NONE=NONE, H=H, D=D, BM=BM, BN=BN,
                                            EDGES=HEADS_EDGES, num_warps=warps, num_stages=stages)
    return o, lse


def head64_dq(q, k, v, start, first, c_end, o, lse, do, scale, config=None):
    """(dq, delta) of the backward of head64_forward (_head64_dq), on contiguous tensors. ``config``: as in
    head64_forward, None: HEAD64_DQ (head64_config)."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, warps, stages = config or head64_config(HEAD64_DQ, q.dtype)
    dq, delta = torch.empty_like(q), torch.empty_like(lse)
    _head64_dq[(triton.cdiv(R, BM), N, H)](q, k, v, start, first, c_end, o, lse, do, delta, dq, scale, scale * LOG2E,
                                           S - R, S, H=H, D=D, BM=BM, BN=BN, EDGES=HEADS_EDGES, num_warps=warps,
                                           num_stages=stages)
    return dq, delta


def head64_dkdv(q, k, v, start, first, c_end, reach, lse, do, delta, n_ctx, scale, config=None):
    """(dk, dv) of the backward of head64_forward (_head64_dkdv), on contiguous tensors. ``config``: as in
    head64_forward, None: HEAD64_DKDV (head64_config)."""
    (N, R, H, D), S = q.shape, k.shape[1]
    BM, BN, warps, stages = config or head64_config(HEAD64_DKDV, q.dtype)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _head64_dkdv[(triton.cdiv(S, BN), N, H)](q, k, v, start, first, c_end, reach, lse, do, delta, dk, dv, scale,
                                             scale * LOG2E, S - R, n_ctx, S, H=H, D=D, BM=BM, BN=BN,
                                             EDGES=HEADS_EDGES, num_warps=warps, num_stages=stages)
    return dk, dv


@torch.library.custom_op("contrastive_forecasting::attention", mutates_args=())
def attention_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor, first: torch.Tensor,
                 c_end: torch.Tensor, reach: torch.Tensor, n_ctx: int, scale: float, dropout: float = 0.0,
                 seed: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(the output of `attention`, the log of the sum of the weights of each token and head: in base 2 at the head
    sizes HEADS_SIZES and 64). One operation for torch.compile, with the operation attention_backward for its
    gradient. ``dropout`` with ``seed``: the dropout of the weights, at the head sizes HEADS_SIZES only."""
    if dropout and q.shape[-1] not in HEADS_SIZES:
        raise ValueError(f"kernels.attention: the dropout needs a head size of {HEADS_SIZES}, not head size "
                         f"{q.shape[-1]}")
    if q.shape[-1] == 64:
        return head64_forward(q, k, v, start, first, c_end, scale)
    if q.shape[-1] in HEADS_SIZES:
        return heads_forward(q, k, v, start, first, c_end, scale, dropout=dropout, seed=seed)
    (N, R, H, D), S = q.shape, k.shape[1]
    o, lse = torch.empty((N, R, H, D), device=q.device, dtype=q.dtype), torch.empty((N, R, H), device=q.device)
    (BM, BN), _ = attention_tiles(q)
    _attn_fwd[(triton.cdiv(R, BM), N, H)](q.contiguous(), k.contiguous(), v.contiguous(), start, first, c_end, o, lse,
                                          scale, S - R, S, NONE=NONE, H=H, D=D, BM=BM, BN=BN, num_warps=4)
    return o, lse


@torch.library.custom_op("contrastive_forecasting::attention_backward", mutates_args=())
def attention_backward_op(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor,
                          first: torch.Tensor, c_end: torch.Tensor, reach: torch.Tensor, o: torch.Tensor,
                          lse: torch.Tensor, n_ctx: int, scale: float, dropout: float = 0.0,
                          seed: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The gradients of q, k and v from the gradient `do` of the output. The dropout draws the mask of the forward
    again from its seed."""
    if q.shape[-1] == 64:
        q, k, v, o, do = (t.contiguous() for t in (q, k, v, o, do))
        dq, delta = head64_dq(q, k, v, start, first, c_end, o, lse, do, scale)
        return (dq, *head64_dkdv(q, k, v, start, first, c_end, reach, lse, do, delta, n_ctx, scale))
    if q.shape[-1] in HEADS_SIZES:
        q, k, v, o, do = (t.contiguous() for t in (q, k, v, o, do))
        dq, delta = heads_dq(q, k, v, start, first, c_end, o, lse, do, scale, dropout=dropout, seed=seed)
        return (dq, *heads_dkdv(q, k, v, start, first, c_end, reach, lse, do, delta, n_ctx, scale, dropout=dropout,
                                seed=seed))
    (N, R, H, D), S = q.shape, k.shape[1]
    q, k, v, o, do = (t.contiguous() for t in (q, k, v, o, do))
    dq, dk, dv, delta = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(lse)
    (BM, BN), key_tiles = attention_tiles(q)
    _attn_dq[(triton.cdiv(R, BM), N, H)](q, k, v, start, first, c_end, o, lse, do, delta, dq, scale, S - R, S, H=H, D=D,
                                         BM=BM, BN=BN, num_warps=4)
    BM, BN = key_tiles
    _attn_dkdv[(triton.cdiv(S, BN), N, H)](q, k, v, start, first, c_end, reach, lse, do, delta, dk, dv, scale, S - R,
                                           n_ctx, S, H=H, D=D, BM=BM, BN=BN, num_warps=4)
    return dq, dk, dv


@attention_op.register_fake
def _(q, k, v, *rest):
    return torch.empty_like(q), q.new_empty(q.shape[:3], dtype=torch.float32)


@attention_backward_op.register_fake
def _(do, q, k, v, *rest):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _attention_setup(ctx, inputs, output):
    *tensors, ctx.n_ctx, ctx.scale, ctx.dropout, seed = inputs
    ctx.save_for_backward(*tensors, *output, seed)


def _attention_backward(ctx, do, _):
    *tensors, seed = ctx.saved_tensors
    return (*attention_backward_op(do, *tensors, ctx.n_ctx, ctx.scale, ctx.dropout, seed), *[None] * 8)


attention_op.register_autograd(_attention_backward, setup_context=_attention_setup)


def attention(q, k, v, start, first, c_end, reach, n_ctx, scale=None, dropout=0.0, seed=None):
    """scaled_dot_product_attention with a time mask in the form of timestral_blocks.Intervals (start, first, c_end,
    reach, n_ctx). k and v [N, S, H, D]: the S tokens. q [N, R, H, D]: the last R of them. -> [N, R, H, D]. The kernels
    read the kept keys only: one half of the context stream, and 1/4 of the 2 streams of the forecaster.

    ``dropout``: the dropout of the weights after the softmax, as dropout_p of scaled_dot_product_attention, at the
    head sizes HEADS_SIZES. The sums of the softmax add all the weights. The kernels keep a weight with the
    probability keep_probability(dropout) and divide it by this probability. A counter-based random number of the
    weight gives the mask: Philox of ``seed`` and of the place of the weight (_heads_keep), as in FlashAttention. Thus
    the backward kernels draw the mask of the forward again. ``seed`` None: dropout_seed draws one."""
    if dropout and seed is None:
        seed = dropout_seed(q.device)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return attention_op(q, k, v, start, first, c_end, reach, n_ctx, scale, dropout, seed)[0]
