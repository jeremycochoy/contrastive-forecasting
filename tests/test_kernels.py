"""The fused kernels of kernels.py against the torch code (#513): the series negatives, the sums of SIGReg, the time
attention, and a step that uses them. The values and the gradients agree to the float32 rounding. The fused losses make
no step wait for the GPU. The kernels need a GPU: on the CPU, the torch code runs, which test_numbers.py tests. With no
GPU, the interpreter of Triton can run the kernels of these tests:

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_kernels.py
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernels  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() and not kernels.INTERPRET,
                                reason="the kernels need a GPU")
DEVICE = "cpu" if kernels.INTERPRET else "cuda"
HALF = torch.float16 if kernels.INTERPRET else torch.bfloat16     # the interpreter has no bf16


@pytest.fixture(autouse=True)
def float32_products():
    """The float32 products of train.py: train_head.main turns TF32 on for the rest of the process. The fixture sets
    the flag to its previous value after the test. From pytest 9.2, monkeypatch removes an attribute that is not in the
    __dict__ of its object, and torch.backends.cuda.matmul gives allow_tf32 by __getattr__: monkeypatch then gets an
    AttributeError."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = tf32


def latents(B, T, C, H, seed=0):
    """(h, the teacher key, the padding): the first third of row 0 and the whole row 2 are padding."""
    g = torch.Generator().manual_seed(seed)
    h = F.normalize(torch.randn(B, T, C, H, generator=g), dim=-1)
    key = F.normalize(torch.randn(B, T, C, H, generator=g), dim=-1)
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :T // 3] = True
    if B > 2:
        pad[2] = True
    return h.to(DEVICE), key.to(DEVICE), pad.to(DEVICE)


def both(fn, monkeypatch, *inputs):
    """[(value, the gradients of the inputs)] of fn with the torch code, then with the fused kernels."""
    out = []
    for mode in ("torch", "fused"):
        monkeypatch.setattr(L, "KERNELS", mode)
        leaves = [t.detach().clone().requires_grad_(t.dtype.is_floating_point and i == 0) for i, t in enumerate(inputs)]
        value = fn(*leaves)
        weight = torch.randn(value.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
        (torch.where(torch.isfinite(value), value, 0) * weight).sum().backward()
        out.append((value.detach(), leaves[0].grad))
    return out


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("dtype, rtol, grad_tol", [(torch.float16, 2e-4, 3e-3), (torch.float32, 1e-6, 1e-5)])
@pytest.mark.parametrize("B,T,C,H,tau", [(6, 33, 1, 320, 1.0), (5, 17, 2, 70, 0.3), (1, 9, 1, 64, 1.0),
                                         (7, 40, 1, 512, 2.5), (4, 9, 1, 640, 1.0)])
def test_series_negatives(B, T, C, H, tau, dtype, rtol, grad_tol, monkeypatch):
    """The float16 products of the kernel: the log sum exp to 2e-4 of its value, the gradient to 3e-3 of its norm. The
    float32 products: to the float32 rounding. A pass holds at most 48 keys, thus the keys need 1 to 6 passes. The
    losses drop the anchors of the padding, and the kernel gives -inf there. A latent wider than 512 dimensions runs
    the torch code."""
    monkeypatch.setattr(kernels, "SERIES_DTYPE", dtype)
    monkeypatch.setattr(kernels, "KEY_PART", 48)
    h, key, pad = latents(B, T, C, H)
    series = lambda a, k, p: L.xs_lse(a, k, p, tau).masked_fill(p[:, :-1], L.NEG_INF)
    (v0, g0), (v1, g1) = both(series, monkeypatch, h[:, :-1], key, pad)
    assert torch.equal(torch.isinf(v0), torch.isinf(v1))   # B = 1: no other row, each value is -inf
    torch.testing.assert_close(v1[torch.isfinite(v0)], v0[torch.isfinite(v0)], rtol=rtol, atol=0)
    assert rel(g1, g0) < grad_tol if g0.norm() > 0 else float(g1.norm()) == 0.0
    if H <= kernels.BH * kernels.MAX_CHUNKS:
        assert bool(torch.isinf(L.xs_lse(h[:, :-1], key, pad, tau))[pad[:, :-1]].all())


def clustered(B, T, C, H, opposite, spread, seed=0):
    """(h, the teacher key, the padding) of latents near one direction u, a collapse: the cosine of 2 latents is about
    1 - spread^2 (0.99 at the spread 0.1). The padding of latents(). ``opposite``: the latents of the odd rows are near
    -u. At tau 0.1, a key of the other side then has the weight exp(score - the largest score) of about e^-20: 0 in
    float16."""
    g = torch.Generator().manual_seed(seed)
    u = F.normalize(torch.randn(H, generator=g, dtype=torch.float64), dim=0)
    side = torch.ones(B, 1, 1, 1, dtype=torch.float64)
    side[1::2] = -1.0 if opposite else 1.0
    near = lambda: F.normalize(side * u + spread * torch.randn(B, T, C, H, generator=g, dtype=torch.float64) / H ** 0.5,
                               dim=-1)
    h, key = near(), near()
    return h.to(DEVICE), key.to(DEVICE), latents(B, T, C, 1)[2]


def against_float64(fn, monkeypatch, *inputs):
    """[(value, the gradient of the first input)] of fn: the fused kernels on float32 inputs, then the torch code in
    float64."""
    out = []
    for mode, dtype in (("fused", torch.float32), ("torch", torch.float64)):
        monkeypatch.setattr(L, "KERNELS", mode)
        leaves = [t.to(dtype) if t.is_floating_point() else t for t in inputs]
        leaves[0] = leaves[0].detach().clone().requires_grad_(True)
        value = fn(*leaves)
        weight = torch.randn(value.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        (torch.where(torch.isfinite(value), value, 0) * weight.to(DEVICE, dtype)).sum().backward()
        out.append((value.detach().double(), leaves[0].grad.double()))
    return out


@pytest.mark.parametrize("positive", L.REP_POSITIVES)
@pytest.mark.parametrize("spread", [0.1, 0.02])
@pytest.mark.parametrize("opposite", [False, True])
@pytest.mark.parametrize("tau", [0.1, 0.3, 1.0])
def test_series_negatives_of_latents_near_each_other(tau, opposite, spread, positive, monkeypatch):
    """The float16 products against float64, with latents near each other (clustered): the log sum exp to 2e-4 of its
    value and its gradient to 3e-3 of its norm, as for random latents (test_series_negatives). L_rep with each positive
    (train.py --rep-positive, the running run has the constant positive at tau 1): its value to 1e-4, and its gradient
    to 1e-3 / spread of its norm. The normalization of h keeps only the part of this gradient across the latents, about
    the spread of it. The float16 sum of the keys has a rounding of at most 2^-11 of its value: thus the error grows as
    1 / spread. With the rounding of an RTX 4090 (gpu_dots.py, in the scripts of the report), it is at most 3.5e-3 at
    the spread 0.1 and 2.1e-2 at 0.02. The interpreter of Triton gives half of it. The float32 products of torch give
    1e-6 and 3e-6."""
    h, key, pad = clustered(6, 33, 1, 320, opposite, spread)
    series = lambda a, k, p: L.xs_lse(a, k, p, tau).masked_fill(p[:, :-1], L.NEG_INF)
    (v1, g1), (v0, g0) = against_float64(series, monkeypatch, h[:, :-1], key, pad)
    finite = torch.isfinite(v0)
    assert torch.equal(torch.isfinite(v1), finite)
    assert float(((v1 - v0)[finite] / v0[finite]).abs().max()) < 2e-4
    assert rel(g1, g0) < 3e-3
    rep = lambda a, k, p: L.rep_loss(a, k, p, tau, negatives=("series",), positive=positive)
    (v1, g1), (v0, g0) = against_float64(rep, monkeypatch, h, key, pad)
    assert abs(float(v1 / v0) - 1) < 1e-4 and rel(g1, g0) < 1e-3 / spread


def test_series_negatives_need_a_teacher_key():
    h, key, pad = latents(3, 9, 1, 64)
    with pytest.raises(ValueError, match="no gradient"):
        kernels.series_lse(h[:, :-1], key.requires_grad_(True), pad, 1.0)


def direct_sums(s, step, knots, keep, g_re, g_im, dtype):
    """(the sums of cos(s w), the sums of sin(s w), the gradient to s of (sums x g_re) + (sums x g_im)): the sum of each
    knot w in torch, in ``dtype``."""
    x = s.detach().to(dtype).requires_grad_(True)
    angles = x.unsqueeze(-1) * (step * (torch.arange(knots, device=x.device, dtype=dtype) - knots // 2))
    kept = keep[None, :, None]
    re, im = (angles.cos() * kept).sum(1), (angles.sin() * kept).sum(1)
    ((re * g_re.to(dtype)).sum() + (im * g_im.to(dtype)).sum()).backward()
    return re.detach(), im.detach(), x.grad


@pytest.mark.parametrize("values", ["random", "sigreg"])
@pytest.mark.parametrize("knots", [17, 5])
def test_the_sums_of_sigreg(knots, values):
    """The sums and their gradient against the direct sums in float64, with dropped columns. The error of each one is
    at most 3 times that of the direct sums in float32 (the torch code): the kernel makes the cosine of each knot from
    the knot before it, and the float32 rounding stays. The worst factor of 10 seeds is 2.4. No error is relative to
    the sums: the knot 0 holds the count of the columns. "random": angles up to 25. "sigreg": the values and the knots
    of loss.sigreg at width 320. The sums of the outer knots and the sine sums cancel there: about sqrt(N) of the N
    terms."""
    g = torch.Generator().manual_seed(3)
    if values == "random":
        s, step = 2.0 * torch.randn(6, 1500, generator=g), 0.4
    else:
        sigma = 320 ** -0.5
        s, step = sigma * torch.randn(6, 1500, generator=g), 2 * (6.0 / sigma) / (knots - 1)
    s = s.to(DEVICE).requires_grad_(True)
    keep = (torch.rand(1500, generator=g) < 0.8).to(DEVICE)
    g_re, g_im = (torch.randn(6, knots, generator=g).to(DEVICE) for _ in range(2))
    re, im = kernels.ecf(s, step, knots, keep)
    ((re * g_re).sum() + (im * g_im).sum()).backward()
    exact = direct_sums(s, step, knots, keep, g_re, g_im, torch.float64)
    for a, b, c in zip((re.detach(), im.detach(), s.grad), direct_sums(s, step, knots, keep, g_re, g_im, torch.float32),
                       exact):
        assert float((a.double() - c).norm()) <= 3 * float((b.double() - c).norm())
    assert float(s.grad[:, ~keep].abs().sum()) == 0.0


def test_the_sums_of_sigreg_need_an_odd_count_of_knots():
    with pytest.raises(ValueError, match="odd"):
        kernels.ecf(torch.zeros(2, 4, device=DEVICE), 0.5, 4)


@pytest.mark.parametrize("B,T,C,H", [(4, 40, 1, 320), (3, 20, 2, 64)])
def test_sigreg(B, T, C, H, monkeypatch):
    h, _, pad = latents(B, T, C, H)
    values = []
    for mode in ("torch", "fused"):
        monkeypatch.setattr(L, "KERNELS", mode)
        z = (3.0 * h).detach().requires_grad_(True)
        torch.manual_seed(5)                       # the random projections of SIGReg
        value = L.sigreg(z, pad, M=256)
        value.backward()
        values.append((value.detach(), z.grad))
    (v0, g0), (v1, g1) = values
    torch.testing.assert_close(v1, v0, rtol=1e-5, atol=0)
    torch.testing.assert_close(g1, g0, rtol=1e-4, atol=1e-7)
    assert float(g1[pad].abs().max()) == 0.0       # a padded latent takes no gradient


@pytest.mark.parametrize("B,T,C,H", [(4, 40, 1, 320), (3, 20, 2, 64), (5, 600, 1, 64)])
def test_sigreg_time(B, T, C, H, monkeypatch):
    """SIGReg on the time axis (#528) with one call of kernels.ecf for each row, against the torch code: the values and
    the gradients agree as those of SIGReg. Row 0 has left padding, row 1 has 1 real latent and row 2 has none: these 2
    rows have no term. 600 times: 2 blocks of the kernel for each row, the second one partial."""
    h, _, pad = latents(B, T, C, H)
    pad[1, 1:] = True
    values = []
    for mode in ("torch", "fused"):
        monkeypatch.setattr(L, "KERNELS", mode)
        z = (3.0 * h).detach().requires_grad_(True)
        torch.manual_seed(5)                       # the random projections of SIGReg
        value = L.sigreg_time(z, pad, M=256)
        value.backward()
        values.append((value.detach(), z.grad))
    (v0, g0), (v1, g1) = values
    torch.testing.assert_close(v1, v0, rtol=1e-5, atol=0)
    torch.testing.assert_close(g1, g0, rtol=1e-4, atol=1e-7)
    assert float(g1[pad].abs().max()) == 0.0 and float(g1[1].abs().max()) == 0.0


@pytest.mark.parametrize("B,T,C,H", [(4, 40, 1, 320), (3, 20, 2, 64), (300, 4, 2, 64)])
def test_sigreg_batch(B, T, C, H, monkeypatch):
    """SIGReg on the batch axis (#528) with one call of kernels.ecf for all the patches, against the torch code: the
    values and the gradients agree as those of SIGReg. Row 0 has left padding and row 2 has no real latent. Patch 1 has
    1 real latent: it has no term. 300 rows of 2 channels: 2 blocks of the kernel for each patch, the second one
    partial."""
    h, _, pad = latents(B, T, C, H)
    pad[:, 1] = True
    pad[1, 1, 0] = False
    values = []
    for mode in ("torch", "fused"):
        monkeypatch.setattr(L, "KERNELS", mode)
        z = (3.0 * h).detach().requires_grad_(True)
        torch.manual_seed(5)                       # the random projections of SIGReg
        value = L.sigreg_batch(z, pad, M=256)
        value.backward()
        values.append((value.detach(), z.grad))
    (v0, g0), (v1, g1) = values
    torch.testing.assert_close(v1, v0, rtol=1e-5, atol=0)
    torch.testing.assert_close(g1, g0, rtol=1e-4, atol=1e-7)
    assert float(g1[pad].abs().max()) == 0.0 and float(g1[:, 1].abs().max()) == 0.0


@pytest.mark.parametrize("loss", ["rep", "joint"])
def test_losses(loss, monkeypatch):
    h, key, pad = latents(6, 33, 1, 128)
    f = F.normalize(h + 0.3 * torch.randn_like(h), dim=-1)
    if loss == "rep":
        fn = lambda h_, k_, p_: L.rep_loss(h_, k_, p_, 1.0)
    else:
        fn = lambda h_, k_, p_: torch.stack(L.contrastive_losses(f, h_, k_, [], p_, 0.3))
    (v0, g0), (v1, g1) = both(fn, monkeypatch, h, key, pad)
    torch.testing.assert_close(v1, v0, rtol=1e-5, atol=1e-6)
    assert rel(g1, g0) < 3e-3


def time_masks(N, T, queries, K=9):
    """(mask, intervals) of N rows of T patches with left padding, the last one of padding only: the context mask, or the
    mask of the 2 streams with random forecast blocks of 1 to K patches. Row 1 has no padding."""
    g = torch.Generator().manual_seed(2)
    pad = torch.arange(T)[None] < torch.randint(0, T, (N, 1), generator=g)
    pad[1], pad[-1] = False, True
    valid = TB.key_validity(pad)
    if not queries:
        return TB.context_mask(valid).to(DEVICE), TB.intervals(valid.to(DEVICE))
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, K, g)
    active = TB.reading_queries(anchor, active, valid)
    return TB.dhf_mask(anchor, active, valid).to(DEVICE), TB.intervals(*(t.to(DEVICE) for t in (valid, anchor, active)))


def attention_pair(mask, iv, skip, heads, head, seed=4):
    """run(fused, dtype): [the output, the gradients of q, k and v] in float32, of kernels.attention with the Intervals
    ``iv`` (fused) or of scaled_dot_product_attention with ``mask``, on random q, k and v of ``heads`` heads of ``head``
    values. The output has the tokens from ``skip`` on."""
    N, S = mask.shape[0], mask.shape[-1]
    g = torch.Generator().manual_seed(seed)
    qkv = [torch.randn(N, S, heads, head, generator=g).to(DEVICE) for _ in range(3)]
    weight = torch.randn(N, S - skip, heads, head, generator=g).to(DEVICE)
    qkv[0] = qkv[0][:, skip:]

    def run(fused, dtype):
        q, k, v = (t.to(dtype).requires_grad_(True) for t in qkv)
        if fused:
            out = kernels.attention(q, k, v, *iv)
        else:
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                 attn_mask=mask[:, None, skip:]).transpose(1, 2)
        return [t.float() for t in (out, *torch.autograd.grad(out, (q, k, v), weight.to(dtype)))]
    return run


@pytest.mark.parametrize("N, T, heads, head", [(4, 100, 2, 64), (3, 64, 1, 32), (3, 30, 3, 16), (3, 50, 1, 128),
                                               (3, 40, 8, 24), (3, 30, 3, 24), (3, 128, 8, 24),
                                               (3, 40, 8, 32), (3, 30, 3, 32), (3, 128, 8, 32),
                                               (3, 40, 4, 64), (3, 40, 8, 64), (3, 30, 3, 64), (3, 128, 8, 64),
                                               (2, 300, 2, 64)])
@pytest.mark.parametrize("streams", ["context", "two", "queries only"])
def test_attention(streams, N, T, heads, head):
    """kernels.attention against scaled_dot_product_attention with the mask: the output and the gradients of q, k and v.
    In float32, they agree to the float32 rounding. In HALF, the kernel is as near to float32 as torch is. With
    float32 at head size 128, the kernels use smaller tiles (kernels.attention_tiles). The head sizes 24 and 32 run
    the kernels of all heads: 8 heads of 24 as in the runs at width 192, 8 heads of 32 as at width 256, and 1 or 3
    heads, in groups of 1 head (heads_grid). The head size 64 runs its own kernels (head64_forward): 4 and 8 heads as
    at width 256 and 512, and 1, 2 or 3 heads. At 128 tokens (and at 300 tokens for the larger tiles of the head size
    64 in HALF), each token of some tiles reads all the keys of a tile, thus the kernels skip the mask there
    (HEADS_EDGES), as in most tiles of a training."""
    mask, iv = time_masks(N, T, streams != "context")
    run = attention_pair(mask, iv, T if streams == "queries only" else 0, heads, head)
    exact = run(False, torch.float32)
    for a, b in zip(run(True, torch.float32), exact):
        assert rel(a, b) < 5e-6
    for a, b, c in zip(run(True, HALF), run(False, HALF), exact):
        assert rel(a, c) < 1.5 * rel(b, c)


def test_the_head_sizes_of_the_attention():
    """kernels.attention_available takes the head sizes 16 and 128 (_attn_fwd), 24 and 32 (_heads_fwd) and 64
    (_head64_fwd) only."""
    sizes = [head for head in range(1, 257) if kernels.attention_available(torch.device(DEVICE), head)]
    assert sizes == [16, 24, 32, 64, 128]


@pytest.mark.parametrize("head, path", [(24, "heads"), (32, "heads"), (64, "head64"), (16, None), (128, None)])
def test_the_kernels_of_each_head_size(head, path, monkeypatch):
    """attention_op and its backward run the kernels of all heads (heads_forward, heads_dq, heads_dkdv) at the head
    sizes 24 and 32 (8 heads at width 192 and 256), the kernels of the head size 64 (head64_forward, head64_dq,
    head64_dkdv) at 64 (8 heads at width 512), and the kernels of one head (_attn_fwd) at the other sizes."""
    calls = []
    for name in [f"{p}_{kernel}" for p in ("heads", "head64") for kernel in ("forward", "dq", "dkdv")]:
        fn = getattr(kernels, name)
        monkeypatch.setattr(kernels, name, lambda *a, _n=name, _f=fn, **k: calls.append(_n) or _f(*a, **k))
    mask, iv = time_masks(2, 40, False)
    run = attention_pair(mask, iv, 0, 2, head)
    run(True, torch.float32)
    assert calls == ([f"{path}_{kernel}" for kernel in ("forward", "dq", "dkdv")] if path else [])


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("k", [1, 8])
@pytest.mark.parametrize("queries_only", [False, True])
def test_attention_of_a_forecast_block(k, queries_only, blank):
    """kernels.attention with TB.forecast_intervals against scaled_dot_product_attention with TB.forecast_mask, in
    float32: the output of all tokens, or of the k query tokens only. The score has no gradient: the backward kernel
    of kernels.attention reads the masks of a training only. ``blank``: the keys of rows 0 to 2 stop before the last
    patch, as the keys of a past covariate row of roll_out stop at its blank latents after the context."""
    g = torch.Generator().manual_seed(5)
    pad = torch.arange(40)[None] < torch.randint(0, 40, (4, 1), generator=g)
    pad[1], pad[-1] = False, True
    valid = TB.key_validity(pad)
    if blank:
        valid[:3] &= torch.arange(40)[None] < torch.tensor([[39], [20], [33]])
    mask, iv = TB.forecast_mask(valid, k).to(DEVICE), TB.forecast_intervals(valid.to(DEVICE), k)
    skip = 40 if queries_only else 0
    q, keys, v = (torch.randn(4, 40 + k, 2, 64, generator=g).to(DEVICE) for _ in range(3))
    out = kernels.attention(q[:, skip:], keys, v, *iv)
    exact = F.scaled_dot_product_attention(q[:, skip:].transpose(1, 2), keys.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None, skip:]).transpose(1, 2)
    assert rel(out, exact) < 5e-6


# ----------------------------------------------------------------------------- the dropout of the attention

def seed_of(value):
    """A seed of the dropout: an int64 tensor of 1 value on the device."""
    return torch.tensor([value], dtype=torch.int64, device=DEVICE)


def dropout_reference(q, k, v, mask, skip, keep, p):
    """The float32 torch attention with the dropout mask ``keep`` [N, R, H, S]: the weights of the softmax, then the
    dropped weights at 0 and the kept weights over the keep probability."""
    s = torch.einsum("nrhd,nshd->nhrs", q, k) * q.shape[-1] ** -0.5
    weights = torch.softmax(s.masked_fill(~mask[:, None, skip:], float("-inf")), dim=-1)
    return torch.einsum("nhrs,nshd->nrhd", weights * keep.transpose(1, 2) / kernels.keep_probability(p), v)


@pytest.mark.parametrize("heads, head", [(8, 32), (8, 24), (3, 32)])
@pytest.mark.parametrize("streams", ["context", "two", "queries only"])
def test_attention_with_dropout(streams, heads, head):
    """kernels.attention with dropout against the float32 torch attention with the mask of kernels.attention_keep for
    the same seed: the output, and the gradients of q, k and v of the backward kernels, which draw the mask again. In
    float32, they agree to the float32 rounding. In HALF, the kernel is as near to float32 as the torch attention in
    HALF. The masks of the runs: the encoder, the 2 streams of the forecaster and its last layer (the query tokens
    only). 8 heads of 32 as at width 256, 8 heads of 24 as at width 192, and 3 heads of 32 in groups of 1 head."""
    T, p, seed = 64, 0.25, seed_of(2026)
    mask, iv = time_masks(3, T, streams != "context")
    skip = T if streams == "queries only" else 0
    N, S = mask.shape[0], mask.shape[-1]
    g = torch.Generator().manual_seed(4)
    qkv = [torch.randn(N, S, heads, head, generator=g).to(DEVICE) for _ in range(3)]
    qkv[0] = qkv[0][:, skip:]
    weight = torch.randn(N, S - skip, heads, head, generator=g).to(DEVICE)
    keep = kernels.attention_keep(seed, N, S - skip, heads, S, p)
    assert 0.6 < keep.float().mean() < 0.9

    def run(fused, dtype):
        q, k, v = (t.to(dtype).requires_grad_(True) for t in qkv)
        out = (kernels.attention(q, k, v, *iv, None, p, seed) if fused
               else dropout_reference(q, k, v, mask, skip, keep, p))
        return [t.detach().float() for t in (out, *torch.autograd.grad(out, (q, k, v), weight.to(dtype)))]
    exact = run(False, torch.float32)
    for a, b in zip(run(True, torch.float32), exact):
        assert rel(a, b) < 5e-6
    for a, b, c in zip(run(True, HALF), run(False, HALF), exact):
        assert rel(a, c) < 1.5 * rel(b, c)


def dropout_reference_by_head(qkv, weight, mask, skip, keep, p):
    """[the output, the gradients of q, k and v] of dropout_reference, with ``weight`` the gradient of the output. One
    row and one head at a time: at 4,096 tokens, the weights of 3 rows of 8 heads take 1.5 GiB in float32."""
    out = [torch.empty_like(t) for t in (weight, *qkv)]
    for n in range(weight.shape[0]):
        for h in range(weight.shape[2]):
            q, k, v = (t[n:n + 1, :, h:h + 1].clone().requires_grad_(True) for t in qkv)
            o = dropout_reference(q, k, v, mask[n:n + 1], skip, keep[n:n + 1, :, h:h + 1], p)
            grads = torch.autograd.grad(o, (q, k, v), weight[n:n + 1, :, h:h + 1])
            for target, value in zip(out, (o.detach(), *grads)):
                target[n:n + 1, :, h:h + 1] = value
    return out


@pytest.mark.parametrize("streams", ["context", "two", "queries only"])
def test_attention_dropout_at_the_shapes_of_the_run(streams):
    """test_attention_with_dropout in float32 at the shapes of the dropout run: 8 heads of 32 (width 256), 2,048
    patches (window 32,768, patch 16), forecast blocks of 1 to 64 patches, and dropout 0.1. The longest block has 64
    patches (Intervals.reach): a dK/dV program of the query keys then reads 3 tiles of 32 query tokens, against 2 with
    blocks of 1 to 9 patches. The interpreter of Triton runs 144 patches, with the same longest block."""
    T, p, seed = 144 if kernels.INTERPRET else 2048, 0.1, seed_of(2026)
    mask, iv = time_masks(3, T, streams != "context", K=64)
    assert int(iv.reach) == (1 if streams == "context" else 64)
    skip = T if streams == "queries only" else 0
    N, S = mask.shape[0], mask.shape[-1]
    g = torch.Generator().manual_seed(4)
    qkv = [torch.randn(N, S, 8, 32, generator=g).to(DEVICE) for _ in range(3)]
    qkv[0] = qkv[0][:, skip:]
    weight = torch.randn(N, S - skip, 8, 32, generator=g).to(DEVICE)
    q, k, v = (t.clone().requires_grad_(True) for t in qkv)
    out = kernels.attention(q, k, v, *iv, None, p, seed)
    fused = [out.detach(), *torch.autograd.grad(out, (q, k, v), weight)]
    keep = kernels.attention_keep(seed, N, S - skip, 8, S, p)
    for a, b in zip(fused, dropout_reference_by_head(qkv, weight, mask, skip, keep, p)):
        assert rel(a, b) < 5e-6


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_dropout_keeps_each_weight_with_the_keep_probability(p):
    """kernels.attention_keep keeps a weight with the probability 1 - p, to the 16 bits of its random number, and the
    masks of 2 neighbours are independent: 2 keys of one Philox call or of 2 calls, 2 tokens, 2 heads, 2 rows. Each
    bound is 5 standard deviations."""
    keep = kernels.attention_keep(seed_of(7), 4, 128, 8, 128, p)
    rate, n = kernels.keep_probability(p), keep.numel()
    assert abs(rate - (1 - p)) < 2 ** -16
    assert abs(float(keep.float().mean()) - rate) < 5 * math.sqrt(rate * (1 - rate) / n)
    for dim, lag in [(3, 1), (3, 2), (3, 7), (3, 8), (1, 1), (2, 1), (0, 1)]:
        size = keep.shape[dim] - lag
        both = float((keep.narrow(dim, 0, size) & keep.narrow(dim, lag, size)).float().mean())
        assert abs(both - rate ** 2) < 5 * math.sqrt(rate ** 2 * (1 - rate ** 2) / (n * size / keep.shape[dim]))


def test_dropout_keeps_the_mean_output():
    """With values of 1, the output of each token is the sum of its kept weights over the keep probability. Its mean
    over the tokens, the heads and 8 seeds is 1, to 5 standard deviations, and the outputs move with the mask."""
    p, (mask, iv) = 0.3, time_masks(3, 64, True)
    N, S = mask.shape[0], mask.shape[-1]
    g = torch.Generator().manual_seed(9)
    q, k = (torch.randn(N, S, 8, 32, generator=g).to(DEVICE) for _ in range(2))
    v = torch.ones(N, S, 8, 32, device=DEVICE)
    out = torch.stack([kernels.attention(q, k, v, *iv, None, p, seed_of(s))[..., 0] for s in range(8)])
    assert torch.allclose(kernels.attention(q, k, v, *iv)[..., 0], torch.ones(()), atol=1e-6)
    assert abs(float(out.mean()) - 1) < 5 * float(out.std()) / math.sqrt(out.numel()) and float(out.std()) > 0.02


def test_the_seed_gives_the_mask():
    """2 calls with the same seed give the same output and the same gradients. Another seed gives another mask: the
    2 masks agree on a weight with the probability r^2 + (1 - r)^2 of 2 independent masks, r the keep probability."""
    mask, iv = time_masks(3, 64, True)
    N, S, p = mask.shape[0], mask.shape[-1], 0.2
    g = torch.Generator().manual_seed(10)
    qkv = [torch.randn(N, S, 8, 32, generator=g).to(DEVICE) for _ in range(3)]

    def run(seed):
        q, k, v = (t.clone().requires_grad_(True) for t in qkv)
        out = kernels.attention(q, k, v, *iv, None, p, seed_of(seed))
        return [out, *torch.autograd.grad(out.square().sum(), (q, k, v))]
    a, b, c = run(11), run(11), run(12)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not any(torch.equal(x, y) for x, y in zip(a, c))
    one, other = (kernels.attention_keep(seed_of(s), N, S, 8, S, p) for s in (11, 12))
    r, n = kernels.keep_probability(p), one.numel()
    same = r ** 2 + (1 - r) ** 2
    assert abs(float((one == other).float().mean()) - same) < 5 * math.sqrt(same * (1 - same) / n)


def generator_state():
    """The state of the generator of DEVICE."""
    return torch.cuda.get_rng_state() if DEVICE == "cuda" else torch.get_rng_state()


def test_dropout_0_is_the_attention_without_dropout():
    """Dropout 0 runs the kernels without dropout: the same output and gradients to the bit, and no draw from the
    generator. With dropout and no seed, kernels.attention draws its seed from the generator of the device of q
    (kernels.dropout_seed)."""
    _, iv = time_masks(3, 64, True)
    g = torch.Generator().manual_seed(12)
    qkv = [torch.randn(3, 128, 8, 32, generator=g).to(DEVICE) for _ in range(3)]

    def run(*dropout):
        q, k, v = (t.clone().requires_grad_(True) for t in qkv)
        out = kernels.attention(q, k, v, *iv, None, *dropout)
        return [out, *torch.autograd.grad(out.square().sum(), (q, k, v))]
    state = generator_state()
    assert all(torch.equal(x, y) for x, y in zip(run(), run(0.0)))
    assert torch.equal(generator_state(), state)
    torch.manual_seed(13)
    seed = kernels.dropout_seed(torch.device(DEVICE))
    torch.manual_seed(13)
    assert all(torch.equal(x, y) for x, y in zip(run(0.2), run(0.2, seed)))
    assert not torch.equal(run(0.2)[0], run(0.2)[0])      # each call draws a new seed


def test_dropout_needs_the_kernels_of_all_heads():
    """The kernels of all heads (head sizes 24 and 32) have the dropout. The other head sizes have none: dropout there
    stops with an error, and the attention of torch runs (attention_available)."""
    sizes = [head for head in range(1, 257) if kernels.attention_available(torch.device(DEVICE), head, 0.1)]
    assert sizes == [24, 32]
    mask, iv = time_masks(2, 40, False)
    q = torch.randn(2, 40, 2, 64, device=DEVICE)
    with pytest.raises(ValueError, match="head size 64"):
        kernels.attention(q, q, q, *iv, None, 0.1)


def frozen_backbone(query_tokens=True, width=64, heads=1):
    """A small Timestral backbone, with the query tokens or with none (window 512, forecast blocks of 8 patches), in
    eval mode, with random weights and float32 layers. ``width`` and ``heads``: width 192 and 8 heads give the heads of
    the runs at width 192 (8 heads of 24)."""
    torch.manual_seed(6)
    backbone = M.build_backbone(arch="timestral", width=width, heads=heads, encoder_layers=2, forecaster_layers=2,
                                query_tokens=query_tokens, block_size=8, window=32, dtype="fp32")
    if query_tokens:
        with torch.no_grad():
            backbone.transformer.forecast_query.normal_()
    return backbone.to(DEVICE).eval()


def frozen_rows():
    """(x [5, 512, 1], the M.Series of the rows): rows 1 and 2 have left padding, row 4 is padding only. Rows 0 and 1
    are a series with a past covariate."""
    x = 10.0 + torch.cumsum(torch.randn(5, 512, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :70], x[2, :300], x[4] = 0.0, 0.0, 0.0
    return x.to(DEVICE), M.Series(torch.tensor([0, 0, 1, 2, -1]), torch.tensor([0, 1, 0, 0, 0]), DEVICE)


@pytest.mark.parametrize("width, heads", [(64, 1), (192, 8)])
def test_the_frozen_passes_with_the_fused_kernels(width, heads, monkeypatch):
    """The passes of a frozen backbone with the time attention of kernels.attention (M.fuse_frozen) against the masks
    of torch, in float32: the latents and the query tokens of a head step of train_head.py, and the B4 forecast of
    score.py (2 forecast blocks). They agree to the float32 rounding. One head of 64, and 8 heads of 24."""
    backbone, (x, series) = frozen_backbone(width=width, heads=heads), frozen_rows()
    head = train_head.make_head("resblock", width, TB.QUANTILES).to(DEVICE).eval()
    ids = torch.zeros(5, dtype=torch.long, device=DEVICE)
    out, calls, attention = [], [], kernels.attention
    monkeypatch.setattr(kernels, "attention", lambda *a: calls.append(1) or attention(*a))
    for fused in (False, True):
        backbone.fused = False
        if fused:
            M.fuse_frozen(backbone, DEVICE)
        assert backbone.fused == fused
        x_norm, keep = train_head.normalise(backbone, x)
        pad = M.patch_padding(backbone.rev_norm.pad_mask, train_head.P)
        torch.manual_seed(7)
        _, h = train_head.frozen_latents(backbone, x_norm, ids, ids, 128, backbone.rev_norm.pad_mask, series)
        copies, _ = train_head.query_pass(backbone, h, pad, x, x_norm, keep, None, series)
        forecast = score.Forecaster(backbone, head, 160, "H", torch.device(DEVICE)).b4(x[:, -512:])
        out.append((h, copies[0], torch.from_numpy(forecast)))
    assert len(calls) == 2 + 2 + 2 + 2 * 2   # the encoder and the query pass, then the encoder and 2 passes of B4
    for a, b in zip(*out):
        assert rel(b, a) < 1e-5


@pytest.mark.parametrize("width, heads", [(64, 1), (192, 8)])
@pytest.mark.parametrize("query_tokens", [True, False])
def test_the_multivariate_b4_with_the_fused_kernels(query_tokens, width, heads, monkeypatch):
    """B4 of score.py --mode multivariate, with the time attention of kernels.attention (M.fuse_frozen) against the
    masks of torch, in float32. Row 1 is a past covariate of row 0, and it is blank after its context: from the second
    pass on, the keys of row 1 stop before the end of the window. 3 forecast blocks of 8, 8 and 4 query tokens, or 20
    passes of one latent with no query tokens (TimestralBackbone.roll_out). The forecasts of each row agree to the
    float32 rounding. One head of 64, and 8 heads of 24."""
    backbone, (x, series) = frozen_backbone(query_tokens, width, heads), frozen_rows()
    head = train_head.make_head("resblock", width, TB.QUANTILES).to(DEVICE).eval()
    out, calls, attention = [], [], kernels.attention
    monkeypatch.setattr(kernels, "attention", lambda *a: calls.append(1) or attention(*a))
    for fused in (False, True):
        backbone.fused = False
        if fused:
            M.fuse_frozen(backbone, DEVICE)
        assert backbone.fused == fused
        out.append(score.Forecaster(backbone, head, 320, "H", torch.device(DEVICE)).b4(x, series))
    assert len(calls) == 2 + 2 * (3 if query_tokens else 20)   # the encoder, then each pass of the forecaster
    for row in range(5):
        assert rel(torch.from_numpy(out[1][row]), torch.from_numpy(out[0][row])) < 1e-5


def test_a_head_step_runs_the_fused_kernels(monkeypatch, tmp_path):
    """train_head.main runs the time attention of kernels.attention for each layer of the frozen backbone."""
    path = tmp_path / "b.pth"
    torch.save(frozen_backbone().state_dict(), path)
    data = Path(__file__).resolve().parent / "data"
    calls, attention = [], kernels.attention
    monkeypatch.setattr(kernels, "attention", lambda *a: calls.append(1) or attention(*a))
    train_head.main(["--backbone", str(path), "--covariates", "--steps", "1", "--batch-size", "4", "--device", DEVICE,
                     "--compile", "false", "--save-dir", str(tmp_path), "--run-name", "h", "--data-root",
                     str(data / "corpus"), "--data-index", str(data / "index.json.gz")])
    assert len(calls) == 4


STEP = ["--arch", "timestral", "--width", "64", "--heads", "2", "--encoder-layers", "2", "--forecaster-layers", "2",
        "--window", "512", "--batch-size", "5", "--compile", "false", "--device", DEVICE]


@pytest.mark.parametrize("flags, layers", [
    (["--query-tokens", "--covariates", "--rep-weight", "1", "--rep-positive", "constant"], 6),
    (["--query-tokens", "--loss", "contrastive", "--forecast-negatives", "matched", "--representation-pair", "false",
      "--tau", "2.5"], 6),
    (["--query-tokens", "--dropkey", "0.3", "--qk-norm", "true"], 4),
    (["--query-tokens", "--width", "40"], 0),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--ema-schedule", "constant", "--width", "192", "--heads",
      "8"], 6),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--width", "256", "--heads", "8"], 6),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--width", "512", "--heads", "8", "--mup", "true",
      "--mup-base-width", "256", "--mup-base-layers", "2", "--mup-init-input", "1", "--mup-init-output", "1"], 6),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--teacher", "none", "--sigreg-t", "1", "--heads", "4"],
     4),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--teacher", "none", "--sigreg-h", "0", "--sigreg-batch",
      "1", "--heads", "4"], 4),
    (["--query-tokens", "--covariates", "--rep-weight", "0", "--teacher", "none", "--sigreg-h", "0", "--sigreg-t", "1",
      "--sigreg-batch", "1", "--sigreg-residual", "1", "--heads", "4"], 6),
    (["--horizons", "3"], 10)])
def test_a_training_step_with_the_fused_kernels(flags, layers, monkeypatch):
    """The loss and the gradients of a step with --kernels fused and with --kernels torch, with float32 layers and
    float32 products in the kernels: they agree to 1e-4, as the kernels of the losses. Rows 1 and 2 have left padding,
    and row 4 is padding only. ``layers``: the passes of a layer with the fused attention, 2 for the encoder of the
    student, 2 for the teacher and 2 for each pass of the forecaster. The torch code runs the encoder of the student with
    DropKey, which drops keys at random, and a head size of 20, which no kernel takes. The flags of the runs at width
    192 (8 heads of 24) and at width 256 (8 heads of 32) run the kernels of all heads. The flags at width 512 (8 heads
    of 64, with muP based on width 256) run the kernels of the head size 64, and muP sets the attention scale
    sqrt(32) / 64 there, not 1 / sqrt(64)."""
    monkeypatch.setattr(kernels, "SERIES_DTYPE", torch.float32)
    x = 10.0 + torch.cumsum(torch.randn(5, 512, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :70], x[2, :300], x[4] = math.nan, math.nan, math.nan   # the rules of Timestral of a model of train.py
    ids = torch.zeros(5, dtype=torch.long, device=DEVICE)
    out, calls, attention = [], [], kernels.attention
    monkeypatch.setattr(kernels, "attention", lambda *a: calls.append(1) or attention(*a))
    for mode in ("torch", "fused"):
        args = train.parse_args(STEP + flags + ["--kernels", mode])
        args.precision = "fp32"
        monkeypatch.setattr(L, "KERNELS", mode)
        torch.manual_seed(0)
        model, _ = train.build(args, torch.device(DEVICE))
        series = M.Series(torch.tensor([0, 0, 1, 2, -1]), torch.tensor([0, 1, 0, 0, 0]),
                          DEVICE) if args.covariates else None
        torch.manual_seed(1)
        loss, _, _ = train.latent_objective(model.train(), x.to(DEVICE), ids, ids, None, None, args, series)
        assert len(calls) == (0 if mode == "torch" else layers)
        loss.backward()
        out.append((loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
    torch.testing.assert_close(out[1][0], out[0][0], rtol=1e-5, atol=0)
    assert rel(out[1][1], out[0][1]) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_losses_do_not_wait_for_the_gpu(monkeypatch):
    """No sync in the forward and the backward of the fused SIGReg, SIGReg on the time axis, SIGReg on the batch axis
    and series negatives."""
    monkeypatch.setattr(L, "KERNELS", "fused")
    h, key, pad = latents(6, 33, 1, 128)
    z = h.detach().requires_grad_(True)
    (L.sigreg(z, pad) + L.sigreg_time(z, pad) + L.sigreg_batch(z, pad)).backward()   # the first call compiles them
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        (L.sigreg(z, pad) + L.sigreg_time(z, pad) + L.sigreg_batch(z, pad) + L.rep_loss(z, key, pad)).backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
