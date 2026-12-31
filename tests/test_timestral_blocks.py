"""The blocks of the Timestral backbone (timestral_blocks.py) against a direct computation of their definitions. The
parity with the code of Timestral is in reports/2026-12-01_timestral_backbone/scripts/parity.py: it needs the
timestral package, which the tests do not install."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402

FUSED = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]


def padded_series(pads=(20, 0), T=64, seed=0):
    """[len(pads), T, 1]: random values with `pad` zeros on the left of each row."""
    g = torch.Generator().manual_seed(seed)
    x = 5.0 + 3.0 * torch.randn(len(pads), T, 1, generator=g)
    for row, pad in enumerate(pads):
        x[row, :pad] = 0.0
    return x


def test_causal_norm_uses_the_values_up_to_the_end_of_each_patch():
    x, P = padded_series(), 16
    norm = M.CausalNorm(patch_size=P)
    x_norm = norm(x)
    for row, pad in enumerate((20, 0)):
        for t in range(pad, x.shape[1]):
            end = (t // P + 1) * P
            real = x[row, pad:end, 0].double().numpy()
            mean, std = real.mean(), real.std(ddof=1) if len(real) > 1 else 0.0
            std = max(std, TB.MIN_SCALE)
            assert norm.mean[row, t, 0].item() == pytest.approx(mean, rel=1e-6)
            assert norm.stdev[row, t, 0].item() == pytest.approx(std, rel=1e-5)
            expected = math.asinh((x[row, t, 0].item() - mean) / std)
            assert x_norm[row, t, 0].item() == pytest.approx(expected, rel=1e-5, abs=1e-5)
    assert bool((x_norm[0, :20] == 0).all()) and bool(norm.pad_mask[0, :20].all())
    assert not bool(norm.pad_mask[0, 20:].any()) and not bool(norm.pad_mask[1].any())


def test_monotone_quantiles():
    raw = torch.randn(7, 3, len(TB.QUANTILES), generator=torch.Generator().manual_seed(1))
    out = TB.monotone_quantiles(raw)
    m = TB.QUANTILES.index(0.5)
    assert torch.equal(out[..., m], raw[..., m])
    assert bool((out[..., 1:] >= out[..., :-1]).all())
    gap = TB.QUANTILE_WIDTH * (TB.QUANTILES[m + 1] - TB.QUANTILES[m]) * F.softplus(raw[..., m + 1])
    torch.testing.assert_close(out[..., m + 1] - out[..., m], gap)
    gap = TB.QUANTILE_WIDTH * (TB.QUANTILES[1] - TB.QUANTILES[0]) * F.softplus(raw[..., 0])
    torch.testing.assert_close(out[..., 1] - out[..., 0], gap)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("levels", ["timestral", "paper"])
def test_the_gaps_of_a_head_give_the_quantiles_bit_for_bit(levels, dtype, tmp_path):
    """A quantile head keeps the gaps of its levels in a float64 buffer (quantile_gaps), not in its save. A compiled
    head reads this tensor in place of a constant that its pass makes: torch.compile can keep the graph of the head
    in its cache (#534). The quantiles and their gradient are those of the gaps that the pass makes, bit for bit, in
    each dtype. The save has the keys of before, thus a save of the code before loads, with the same outputs."""
    import train_head
    levels = TB.QUANTILES if levels == "timestral" else train_head.L.QUANTILES
    head = train_head.make_head("resblock", 32, levels).eval()
    raw = torch.randn(7, 3, len(levels), generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(dtype)
    weight = torch.randn(raw.shape, generator=torch.Generator().manual_seed(2), dtype=torch.float64).to(dtype)
    out = []
    for gaps in (None, head.quantile_gaps):
        x = raw.clone().requires_grad_(True)
        quantiles = TB.monotone_quantiles(x, levels, gaps=gaps)
        (quantiles * weight).sum().backward()
        out.append((quantiles.detach(), x.grad))
    assert head.quantile_gaps.dtype == torch.float64
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    state = head.state_dict()
    assert not any(key.endswith("quantile_gaps") for key in state)
    torch.save(state, tmp_path / "h.pth")
    loaded = train_head.load_head(str(tmp_path / "h.pth"), 32)
    latents = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert torch.equal(loaded(latents), head(latents))


def test_rope_depends_on_the_distance_of_the_positions():
    g = torch.Generator().manual_seed(2)
    q, k = torch.randn(1, 2, 3, 16, generator=g), torch.randn(1, 2, 3, 16, generator=g)
    rope = TB.Rotary(16)

    def score(shift):
        cos, sin = rope.tables(torch.tensor([3, 10]) + shift)
        qr, kr = TB.rotate(q, cos, sin), TB.rotate(k, cos, sin)
        return (qr[0, 1] * kr[0, 0]).sum(-1)
    torch.testing.assert_close(score(0), score(40))
    cos, sin = rope.tables(torch.tensor([5]))
    assert torch.equal(cos[0, 4:8], torch.ones(4)) and torch.equal(sin[0, 4:8], torch.zeros(4))  # 8 of 16 rotate


def test_the_masks_of_the_query_tokens():
    # One row of 6 patches: patch 0 is left padding. The blocks are [1, 2], [3] and [4, 5].
    valid = torch.tensor([[False, True, True, True, True, True]])
    anchor = torch.tensor([[0, 1, 1, 3, 4, 4]])
    active = torch.tensor([[False, True, True, True, True, True]])
    mask = TB.dhf_mask(anchor, active, valid)[0]
    ctx, q = mask[:6, :6], mask[6:, :6]
    assert torch.equal(ctx, TB.context_mask(valid)[0])
    assert torch.equal(ctx[3], torch.tensor([False, True, True, True, False, False]))
    assert torch.equal(ctx[0], torch.tensor([True, False, False, False, False, False]))
    assert not bool(mask[:6, 6:].any())                                      # a context token never reads a query
    assert torch.equal(q[2], torch.tensor([False, False, False, False, False, False]))   # reads before patch 1: none
    assert torch.equal(q[3], torch.tensor([False, True, True, False, False, False]))
    assert torch.equal(q[5], torch.tensor([False, True, True, True, False, False]))
    qq = mask[6:, 6:]
    assert torch.equal(qq[2], torch.tensor([False, True, True, False, False, False]))   # its block, up to itself
    assert torch.equal(qq[5], torch.tensor([False, False, False, False, True, True]))
    forecast = TB.forecast_mask(valid, 2)[0]
    assert torch.equal(forecast[6:, :6], valid.expand(2, 6)) and torch.equal(forecast[6:, 6:], torch.ones(2, 2).tril() > 0)


def streams(rows=12, T=40, K=6, seed=9, blank=False):
    """(valid, anchor, active) of random rows: left padding of 0 to T patches, and forecast blocks of 1 to K patches.
    The last 2 rows: the blocks of shifted_blocks, which start before patch 0, and a row of padding only. As with
    --covariates, a block that reads no valid key is not active. ``blank``: the keys of each row stop at a random
    patch, as the keys of a past covariate row in roll_out stop at its blank latents after the context. The keys of
    row 1 are then the 2 patches before its last patch."""
    g = torch.Generator().manual_seed(seed)
    pads = torch.randint(0, T, (rows,), generator=g)
    pads[0], pads[-1] = 0, T
    valid = torch.arange(T)[None] >= pads[:, None]
    anchor, active = TB.sample_blocks(torch.randint(1, T, (rows,), generator=g), T, K, g)
    anchor[-2:], active[-2:] = TB.shifted_blocks(2, T, K, 2)
    if blank:
        valid &= torch.arange(T)[None] < torch.randint(0, T + 1, (rows, 1), generator=g)
        valid[1] = (torch.arange(T) >= T - 3) & (torch.arange(T) < T - 1)
    active[:-2] = TB.reading_queries(anchor[:-2], active[:-2], valid[:-2])
    return valid, anchor, active


def interval_keys(iv):
    """[N, S, S]: True where token i reads key j in the Intervals ``iv``: the context keys first .. c_end_i - 1, then
    the keys start_i .. i of its stream. kernels.attention adds the 2 intervals, thus they share no key."""
    S = iv.start.shape[1]
    i, j = torch.arange(S)[None, :, None], torch.arange(S)[None, None, :]
    context = (j >= iv.first[:, None, None]) & (j < iv.c_end[:, :, None])
    own = (j >= iv.start[:, :, None]) & (j <= i)
    assert not bool((context & own).any())
    return context | own


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("queries", [False, True])
def test_the_intervals_are_those_of_the_masks(queries, blank):
    """TB.intervals gives the keys of context_mask and of dhf_mask, and lag_mask reads them in the 2 forms. ``blank``:
    the keys of a row stop before its last patch (streams)."""
    valid, anchor, active = streams(blank=blank)
    T = valid.shape[1]
    mask = TB.dhf_mask(anchor, active, valid) if queries else TB.context_mask(valid)
    iv = TB.intervals(valid, anchor, active) if queries else TB.intervals(valid)
    S, n_ctx = mask.shape[-1], T if queries else None
    assert torch.equal(interval_keys(iv), mask)
    assert iv.n_ctx == T and bool((torch.arange(S)[None] - iv.start)[:, T:].lt(iv.reach).all())
    for lag in (1, 2):
        assert torch.equal(TB.lag_mask(iv, n_ctx, lag), TB.lag_mask(mask, n_ctx, lag))


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("k", [1, 5])
def test_the_intervals_of_a_forecast_block(k, blank):
    """TB.forecast_intervals gives the keys of forecast_mask: the context mask, then k query tokens that read each valid
    context key and the query tokens before them. lag_mask reads them in the 2 forms. ``blank``: the keys of a row stop
    before its last patch (streams)."""
    valid = streams(blank=blank)[0]
    L = valid.shape[1]
    mask, iv = TB.forecast_mask(valid, k), TB.forecast_intervals(valid, k)
    assert torch.equal(interval_keys(iv), mask)
    assert (iv.n_ctx, int(iv.reach)) == (L, k)
    for lag in (1, 2):
        assert torch.equal(TB.lag_mask(iv, L, lag), TB.lag_mask(mask, L, lag))


def test_the_intervals_of_each_run_of_keys():
    """Each run of keys in 6 patches: the keys of roll_out go from the first real patch of a row to its last patch, or
    to the blank latents of a past covariate row after its context. TB.intervals and TB.forecast_intervals give the
    keys of the masks, and lag_mask reads them in the 2 forms. With the keys [True, True, False] (the audit of the head
    speed round, #513), each query token reads the keys 0 and 1."""
    p = torch.arange(6)
    valid = torch.stack([(p >= a) & (p < b) for a in range(7) for b in range(a, 7)])
    for k in (0, 1, 4):
        mask = TB.forecast_mask(valid, k) if k else TB.context_mask(valid)
        iv = TB.forecast_intervals(valid, k) if k else TB.intervals(valid)
        assert torch.equal(interval_keys(iv), mask)
        for lag in (1, 2):
            assert torch.equal(TB.lag_mask(iv, 6, lag), TB.lag_mask(mask, 6, lag))
    keys = interval_keys(TB.forecast_intervals(torch.tensor([[True, True, False]]), 2))[0]
    assert torch.equal(keys[3:, :3], torch.tensor([[True, True, False]] * 2))


@pytest.mark.parametrize("flags", [{}, dict(qk_norm=True, attn_out_norm=True), dict(variate=True)])
def test_the_outputs_of_the_queries_only(flags):
    """With queries_only, a layer gives the outputs of the query tokens, and the gradients of these outputs."""
    torch.manual_seed(10)
    layer = TB.TimestralLayer(32, 2, dtype="fp32", **flags).train()
    valid, anchor, active = streams(rows=4)
    T = valid.shape[1]
    rows = torch.tensor([0, 0, 1, 1])
    series = TB.variate_mask(rows, torch.zeros(4), valid, T, active) if flags.get("variate") else None
    cos, sin = TB.Rotary(16).tables(torch.arange(T).repeat(2))
    x, weight = torch.randn(4, 2 * T, 32, requires_grad=True), torch.randn(4, T, 32)
    out = []
    for only in (False, True):
        y = layer(x, TB.dhf_mask(anchor, active, valid), cos, sin, T, series, only)[:, 0 if only else T:]
        out.append([y] + list(torch.autograd.grad((y * weight).sum(), [x, *layer.parameters()])))
    for a, b in zip(*out):
        assert float((b - a).norm()) <= 1e-5 * float(a.norm())


def test_the_blocks_tile_the_patches_after_the_start():
    torch.manual_seed(3)
    start = torch.tensor([1, 4, 9])
    anchor, active = TB.sample_blocks(start, 40, 4)
    p = torch.arange(40)
    assert torch.equal(active, p[None] >= start[:, None])
    gap = p[None] - anchor
    assert bool(((gap >= 0) & (gap < 4))[active].all())
    assert bool((anchor[active] >= start.repeat_interleave(active.sum(1))).all())
    anchor, active = TB.shifted_blocks(2, 10, 4, 1)
    assert torch.equal(anchor[0], torch.tensor([-3, 1, 1, 1, 1, 5, 5, 5, 5, 9])) and bool(active.all())


def test_the_conv_reads_its_stream_only():
    g = torch.Generator().manual_seed(4)
    weight, x = torch.randn(8, 1, 3, generator=g), torch.randn(2, 12, 8, generator=g)
    valid = torch.ones(2, 6, dtype=torch.bool)
    anchor, active = TB.shifted_blocks(2, 6, 3, 0)
    mask = TB.dhf_mask(anchor, active, valid)
    out = TB.masked_conv(x, weight, mask, 6)
    # The context stream with all keys valid is the conv of the paper model.
    conv = torch.nn.Conv1d(8, 8, 3, groups=8, bias=False)
    conv.weight.data.copy_(weight)
    torch.testing.assert_close(out[:, :6], conv(F.pad(x[:, :6].transpose(1, 2), (2, 0))).transpose(1, 2))
    y = x.clone()
    y[:, :6] = torch.randn(2, 6, 8, generator=g)
    torch.testing.assert_close(TB.masked_conv(y, weight, mask, 6)[:, 6:], out[:, 6:])   # a query reads no context
    # The query of a new block reads no query of the block before it: here patches 3 and 0 start a block.
    torch.testing.assert_close(out[:, 9], x[:, 9] * weight[:, 0, 2])
    # A context token reads no key of the left padding.
    valid[:, :2] = False
    out = TB.masked_conv(x, weight, TB.dhf_mask(anchor, active, valid), 6)
    torch.testing.assert_close(out[:, 3], x[:, 3] * weight[:, 0, 2] + x[:, 2] * weight[:, 0, 1])


def test_the_variate_attention_reads_its_own_row():
    # In the Timestral runs on our data, each channel is a series of its own (to_rows of timestral-reproduction).
    attn = TB.Attention(16, 2, is_time=False)
    x = torch.randn(3, 5, 16, generator=torch.Generator().manual_seed(5))
    cos, sin = TB.Rotary(8).tables(torch.arange(5))
    v = attn.wQKV(x).reshape(3, 5, 3, 8, 2)[:, :, 2].transpose(-1, -2).reshape(3, 5, 16)
    torch.testing.assert_close(attn(x, None, cos, sin), attn.wO(v * attn.gate(x).sigmoid()))


@pytest.mark.parametrize("variate", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU")])])
def test_the_attention_runs_a_fused_kernel(device, variate):
    # The math kernel of scaled_dot_product_attention keeps the attention weights of each head in memory. A fused
    # kernel needs a stride of 1 on the head size, as q, k and v of Timestral have (layers.py, Attention._qkv). It gives
    # the output and the gradients of the math kernel: to 1e-5 of the largest value in fp32 on the CPU, and to 1e-2 in
    # bf16 on a GPU (the largest gap over 20 seeds: 1.1e-3 for the output, 2.5e-3 for the gradients).
    # variate: also the variate attention of --covariates, with rows 0 and 1 in one series.
    torch.manual_seed(8)
    layer = TB.TimestralLayer(128, 2, variate=variate).to(device).train()   # a head size of 64, as in run 1
    x = torch.randn(3, 24, 128, device=device, requires_grad=True)
    pad = torch.zeros(3, 24, dtype=torch.bool, device=device)
    pad[0, :5] = True
    valid = TB.key_validity(pad)
    mask = TB.context_mask(valid)
    series = TB.variate_mask(torch.tensor([0, 0, 1]).to(device), torch.zeros(3).to(device), valid) if variate else None
    cos, sin = TB.Rotary(64).to(device).tables(torch.arange(24))

    def run(backends):
        x.grad = None
        with sdpa_kernel(backends):
            out = layer(x, mask, cos, sin, variate_mask=series)
            out.square().mean().backward()
        return out.detach(), x.grad

    tolerance = 1e-2 if device == "cuda" else 1e-5
    for fused, reference in zip(run(FUSED), run([SDPBackend.MATH])):
        torch.testing.assert_close(fused, reference, rtol=0, atol=tolerance * reference.abs().max().item())


@pytest.mark.parametrize("variate", [False, True])
def test_a_layer_is_causal(variate):
    torch.manual_seed(6)
    layer = TB.TimestralLayer(32, 2, variate=variate, dtype="fp32").eval()
    x, valid = torch.randn(2, 10, 32), torch.ones(2, 10, dtype=torch.bool)
    cos, sin = TB.Rotary(16).tables(torch.arange(10))
    out = layer(x, TB.context_mask(valid), cos, sin)
    y = x.clone()
    y[:, 6:] = torch.randn(2, 4, 32)
    torch.testing.assert_close(layer(y, TB.context_mask(valid), cos, sin)[:, :6], out[:, :6])
    assert np.isfinite(out.detach().numpy()).all()


@pytest.mark.parametrize("flag", [dict(qk_norm=True), dict(attn_out_norm=True), dict(block_norm="layer"),
                                  dict(ffn="gelu"), dict(dropout=0.1), dict(ffn="gelu", dropout=0.1)])
def test_each_flag_of_our_blocks_in_a_layer(flag):
    # The flag puts our block in the layer, and the layer trains: a finite output and finite gradients.
    torch.manual_seed(7)
    layer = TB.TimestralLayer(32, 2, variate=True, dtype="fp32", **flag).train()
    checks = {"qk_norm": lambda: isinstance(layer.attns[0].q_norm, torch.nn.RMSNorm),
              "attn_out_norm": lambda: isinstance(layer.attn_out_rms, torch.nn.RMSNorm),
              "block_norm": lambda: all(isinstance(n, torch.nn.LayerNorm) for n in [*layer.attn_norms, layer.mlp_norm]),
              "ffn": lambda: isinstance(layer.mlp, TB.GeluMLP)}
    assert all(checks[k]() for k in flag if k in checks)
    x, valid = torch.randn(2, 10, 32, requires_grad=True), torch.ones(2, 10, dtype=torch.bool)
    cos, sin = TB.Rotary(16).tables(torch.arange(10))
    out = layer(x, TB.context_mask(valid), cos, sin)
    out.square().mean().backward()
    assert bool(torch.isfinite(out).all()) and all(bool(torch.isfinite(p.grad).all()) for p in layer.parameters()
                                                   if p.grad is not None)
    if "dropout" in flag:   # two passes in training draw different masks
        assert not torch.equal(out, layer(x, TB.context_mask(valid), cos, sin))
