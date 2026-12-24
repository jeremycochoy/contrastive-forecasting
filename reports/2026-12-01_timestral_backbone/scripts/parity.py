"""The parity of the copied blocks with the code of Timestral: the same weights and the same input give the same output.

    PY=/home/jupyter/rnd_runs/timestral-reproduction-1/code_19d6b17/.venv/bin/python   # timestral at a534bdbd
    git -C /home/jupyter/timestral-reproduction archive 7b6bfa2 timestral_repro | tar -x -C /tmp/timestral_7b6bfa2
    $PY reports/2026-12-01_timestral_backbone/scripts/parity.py --timestral-repro /tmp/timestral_7b6bfa2

The python must import the released package timestral (github.com/mistralai/timestral at a534bdbd). The folder of
--timestral-repro holds timestral_repro of jeremycochoy/timestral-reproduction at 7b6bfa2, for the conv of our model in a
Timestral block (conv.py) and the forecast blocks of the training (dhf.py). The blocks run in float32 on the CPU, at the
shape of run 1 (width 320, 5 heads of 64). Each line gives the block, its source with the line of the definition, and
the largest absolute difference of the outputs. A mask or a draw must be equal.
"""
import argparse
import inspect
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
WIDTH, HEADS, ROWS, PATCHES, P = 320, 5, 6, 12, 16


def source(obj):
    """'<package path>:<line>' of the definition of obj."""
    path = Path(inspect.getsourcefile(obj))
    package = next(i for i, part in enumerate(path.parts) if part in ("timestral", "timestral_repro"))
    return f"{'/'.join(path.parts[package:])}:{inspect.getsourcelines(obj)[1]}"


def report(lines, block, obj, ours, theirs):
    diff = (ours.double() - theirs.double()).abs().max().item() if ours.dtype.is_floating_point else (
        0.0 if torch.equal(ours, theirs) else float("inf"))
    lines.append((block, source(obj), diff))


def timestral_model(conv=False):
    """A Timestral model of patch 16 at the width of run 1, with the 4 blocks time, time, time, time_variate."""
    from timestral import TimestralConfig, TimestralModel
    from timestral_repro.conv import ConvConfig, depthwise_conv_
    from timestral_repro.model import TIMESTRAL_5M
    config = {**TIMESTRAL_5M, "patch_size": P, "d_model": WIDTH, "num_heads": HEADS,
              "mlp_hidden_dim": round(8 * WIDTH / 3), "block_schedule": ["time", "time", "time", "time_variate"],
              "context_length": PATCHES * P}
    torch.manual_seed(0)
    model = depthwise_conv_(TimestralModel(ConvConfig.from_dict({**config, "depthwise_conv": 3}) if conv
                                           else TimestralConfig.from_dict(config)))
    with torch.no_grad():   # random norm scales, so that the parity also tests them
        for name, p in model.named_parameters():
            if name.endswith(".scale"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
    return model.eval()


def our_layer(block, variate, conv):
    """Our TimestralLayer with the weights of the Timestral block."""
    import timestral_blocks as TB
    layer = TB.TimestralLayer(WIDTH, HEADS, variate=variate, conv=3 if conv else 0, dtype="fp32").eval()
    state = {k.replace("._gate.", ".gate."): v for k, v in block.state_dict().items()}
    layer.load_state_dict(state)
    return layer


def series():
    """(x [ROWS, T], observed [ROWS, T]): random walks, with left padding in 3 rows (one ends inside a patch)."""
    g = torch.Generator().manual_seed(1)
    x = 50.0 + torch.cumsum(3.0 * torch.randn(ROWS, PATCHES * P, generator=g), dim=1)
    observed = torch.ones_like(x, dtype=torch.bool)
    for row, pad in ((0, 37), (2, 64), (4, 5)):
        x[row, :pad], observed[row, :pad] = 0.0, False
    return x, observed


def check_input_block(lines):
    import model as M
    from timestral.model import PatchRepresentation
    from timestral.scaler import apply_affine_asinh_masked, causal_patch_loc_scale
    model = timestral_model()
    x, observed = series()
    scaled, loc, scale = model.scale(x, observed)
    norm = M.CausalNorm(P)
    ours = norm(x.unsqueeze(-1))[..., 0]
    report(lines, "input block: mean, causal, at the end of each patch", causal_patch_loc_scale, norm.mean[..., 0], loc)
    report(lines, "input block: standard deviation", causal_patch_loc_scale, norm.stdev[..., 0], scale)
    report(lines, "input block: asinh of the normalised value", apply_affine_asinh_masked, ours, scaled)
    embed = M.PatchEmbedding(2 * P, WIDTH)
    proj = model.representation.patch_proj
    embed.load_state_dict({k: v for k, v in proj.state_dict().items()})
    flags = (~observed).float().view(ROWS, PATCHES, P)
    inputs = torch.cat([ours.view(ROWS, PATCHES, P), flags], dim=-1)
    report(lines, "patch embedding: values and missing flags, residual block", PatchRepresentation,
           embed(inputs), model.representation(scaled, observed))


def check_layers(lines):
    import timestral_blocks as TB
    from timestral.layers import RMSNorm, SinCosRoPE, TransformerBlock
    model = timestral_model()
    g = torch.Generator().manual_seed(2)
    x = torch.randn(ROWS, PATCHES, WIDTH, generator=g)
    _, observed = series()
    valid = TB.key_validity(~observed.view(ROWS, PATCHES, P).any(-1))
    positions = torch.arange(PATCHES)
    cos, sin = model.transformer.rope(x, positions.expand(ROWS, -1))
    rope = TB.Rotary(WIDTH // HEADS)
    ours_cos, ours_sin = rope.tables(positions)
    report(lines, "RoPE, theta 10,000, half of each head", SinCosRoPE, ours_cos.expand(ROWS, -1, -1), cos)
    mask = TB.context_mask(valid)
    variate = torch.eye(ROWS, dtype=torch.bool).expand(PATCHES, 1, ROWS, ROWS)   # each row is its own series
    for index, variate_on in ((0, False), (3, True)):
        block = model.transformer.layers[index]
        layer = our_layer(block, variate_on, conv=False)
        name = "time_variate" if variate_on else "time"
        report(lines, f"block {name}: RMSNorm, RoPE, attention, gate, SwiGLU", TransformerBlock,
               layer(x, mask, ours_cos, ours_sin), block(x, mask[:, None], variate, cos, sin))
    norm = TB.RMSNorm(WIDTH)
    norm.load_state_dict(model.transformer.out_norm.state_dict())
    report(lines, "last norm: RMSNorm with a learned scale", RMSNorm, norm(x), model.transformer.out_norm(x))


def check_query_tokens(lines):
    """The blocks with the conv of our model on the 2 streams of the query tokens (DHF), and the masks and the draws."""
    import timestral_blocks as TB
    from timestral.layers import TwoStreamMask
    from timestral.masks import (build_forecast_time_mask, build_two_stream_positions, build_two_stream_variate_mask,
                                 compute_enc_key_validity, enc_causal_mask)
    from timestral.model import monotone_quantiles
    from timestral_repro.conv import ConvBlock
    from timestral_repro.dhf import build_dhf_time_mask, sample_block_anchors
    _, observed = series()
    obs_per_patch = observed.view(ROWS, PATCHES, P).any(-1)
    valid = TB.key_validity(~obs_per_patch)
    report(lines, "the keys: the patches from the first real patch on", compute_enc_key_validity, valid,
           compute_enc_key_validity(obs_per_patch, True))
    report(lines, "context mask: causal over the keys", enc_causal_mask, TB.context_mask(valid), enc_causal_mask(valid))
    first = obs_per_patch.float().argmax(-1)
    anchor, active = TB.sample_blocks(first + 1, PATCHES, 4, torch.Generator().manual_seed(3))
    theirs = sample_block_anchors(first + 1, PATCHES, 4, torch.Generator().manual_seed(3))
    report(lines, "forecast blocks of 1 to 4 patches: anchors", sample_block_anchors, anchor, theirs[0])
    report(lines, "forecast blocks: the queries in a block", sample_block_anchors, active, theirs[1])
    mask = TB.dhf_mask(anchor, active, valid)
    report(lines, "mask of the training: context, then query tokens", build_dhf_time_mask, mask,
           build_dhf_time_mask(anchor, active, valid)[:, 0])
    report(lines, "mask of the decode: k query tokens after the context", build_forecast_time_mask,
           TB.forecast_mask(valid, 3), build_forecast_time_mask(PATCHES, 3, valid, valid.device)[:, 0])
    model = timestral_model(conv=True)
    x = torch.randn(ROWS, 2 * PATCHES, WIDTH, generator=torch.Generator().manual_seed(4))
    positions = build_two_stream_positions(PATCHES, first)   # Timestral anchors the positions at the first patch
    cos, sin = model.transformer.rope(x, positions)
    ours_cos, ours_sin = TB.Rotary(WIDTH // HEADS).tables(torch.arange(PATCHES).repeat(2))
    variate = build_two_stream_variate_mask(torch.arange(ROWS), valid, PATCHES)
    for index, variate_on in ((0, False), (3, True)):
        block = model.transformer.layers[index]
        layer = our_layer(block, variate_on, conv=True)
        name = "time_variate" if variate_on else "time"
        report(lines, f"block {name} with the conv of kernel 3, 2 streams", ConvBlock,
               layer(x, mask, ours_cos, ours_sin, PATCHES),
               block(x, TwoStreamMask(mask=mask[:, None], enc_len=PATCHES), variate, cos, sin))
    raw = torch.randn(ROWS, PATCHES, len(TB.QUANTILES), generator=torch.Generator().manual_seed(5))
    report(lines, "quantile output: 21 levels that cannot cross", monotone_quantiles,
           TB.monotone_quantiles(raw), monotone_quantiles(raw, TB.QUANTILES, TB.QUANTILE_WIDTH))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--timestral-repro", required=True, help="a folder that holds timestral_repro at 7b6bfa2")
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), args.timestral_repro]
    os.chdir(ROOT)
    torch.set_grad_enabled(False)
    lines = []
    check_input_block(lines)
    check_layers(lines)
    check_query_tokens(lines)
    import timestral
    print(f"timestral: {Path(timestral.__file__).parent}, timestral_repro: {args.timestral_repro}")
    width = max(len(b) for b, _, _ in lines)
    for block, where, diff in lines:
        print(f"{block:<{width}}  {where:<40}  {diff:.2e}")
    worst = max(d for _, _, d in lines)
    print(f"largest difference: {worst:.2e} ({'PASS' if worst < 1e-4 else 'FAIL'})")


if __name__ == "__main__":
    main()
