"""The fused kernels of kernels.py against the torch code (#513): the series negatives, the sums of SIGReg, and the
losses that read them. The values and the gradients agree to the float32 rounding. The fused losses make no step wait
for the GPU. The kernels need a GPU: on the CPU, the torch code runs, which test_numbers.py tests. With no GPU, the
interpreter of Triton can run the kernels of these tests:

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_kernels.py
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernels  # noqa: E402
import loss as L  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() and not kernels.INTERPRET,
                                reason="the kernels need a GPU")
DEVICE = "cpu" if kernels.INTERPRET else "cuda"


@pytest.fixture(autouse=True)
def float32_products(monkeypatch):
    """The float32 products of train.py: train_head.main turns TF32 on for the rest of the process."""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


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


def test_series_negatives_need_a_teacher_key():
    h, key, pad = latents(3, 9, 1, 64)
    with pytest.raises(ValueError, match="no gradient"):
        kernels.series_lse(h[:, :-1], key.requires_grad_(True), pad, 1.0)


@pytest.mark.parametrize("knots", [17, 5])
def test_the_sums_of_sigreg(knots):
    """The sums and their gradient against the direct sums in float64, with dropped columns. The angles go up to 25:
    the kernel makes the cosine of each knot from the knot before it, and the float32 rounding stays."""
    g = torch.Generator().manual_seed(3)
    s = (2.0 * torch.randn(6, 1500, generator=g)).to(DEVICE).requires_grad_(True)
    keep = (torch.rand(1500, generator=g) < 0.8).to(DEVICE)
    g_re, g_im = (torch.randn(6, knots, generator=g).to(DEVICE) for _ in range(2))
    step = 0.4
    re, im = kernels.ecf(s, step, knots, keep)
    ((re * g_re).sum() + (im * g_im).sum()).backward()
    x = s.detach().double().requires_grad_(True)
    angles = x.unsqueeze(-1) * (step * (torch.arange(knots, device=x.device) - knots // 2))
    kept = keep[None, :, None]
    re64, im64 = (angles.cos() * kept).sum(1), (angles.sin() * kept).sum(1)
    ((re64 * g_re).sum() + (im64 * g_im).sum()).backward()
    for a, b, size in ((re, re64, re64), (im, im64, re64), (s.grad, x.grad, x.grad)):
        assert float((a.double() - b).norm()) <= 2e-6 * float(size.norm())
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_losses_do_not_wait_for_the_gpu(monkeypatch):
    """No sync in the forward and the backward of the fused SIGReg and series negatives."""
    monkeypatch.setattr(L, "KERNELS", "fused")
    h, key, pad = latents(6, 33, 1, 128)
    z = h.detach().requires_grad_(True)
    L.sigreg(z, pad).backward()                    # the first call compiles the kernels
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        (L.sigreg(z, pad) + L.rep_loss(z, key, pad)).backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
