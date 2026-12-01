"""The Timestral backbone (--arch timestral) end to end: the training, the head and the B4 score, with the default
blocks, with the query tokens, and with each flag that turns one of our blocks on again. Then the proofs that the
query tokens of the training, of the head and of the B4 decode give the same forecasts, that no forecast reads a
later value, and that the advance decode is B4 up to 4 patches. The models are small: a test of a code path does not
need the full width."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# 2 real rows, 1 composite row and 1 crossfade row: the yearly rows of the corpus have no target.
TINY = ["--arch", "timestral", "--width", "32", "--heads", "2", "--encoder-layers", "1", "--forecaster-layers", "1",
        "--steps", "2", "--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--seed", "2",
        "--warmup", "1", "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "",
        "--run-name", "t"] + CORPUS
HEAD = ["--head", "resblock", "--steps", "1", "--batch-size", "4", "--device", "cpu", "--run-name", "h"] + CORPUS
# Each case turns on flags of the Timestral backbone. "4 blocks" has the variate attention of block 4. The flags of our
# layer run together in "our layer", and each one alone in test_timestral_blocks.py.
OUR_LAYER = ["--qk-norm", "true", "--attn-out-norm", "true", "--block-norm", "layer", "--ffn", "gelu", "--dropout", "0.1"]
CASES = {"default": [], "query tokens": ["--query-tokens"], "contrastive": ["--loss", "contrastive", "--query-tokens"],
         "4 blocks": ["--encoder-layers", "2", "--forecaster-layers", "2", "--query-tokens", "--dropout", "0.1"],
         "norm ewma": ["--norm", "ewma"], "gru": ["--patch-embedding", "gru"],
         "time scale": ["--time-scale-embedding", "learned"], "sphere": ["--latent-sphere", "true", "--query-tokens"],
         "our layer": OUR_LAYER, "dropkey": ["--dropkey", "0.7"], "mup": ["--mup", "true", "--query-tokens"]}
HORIZON = 80   # 5 patches: 2 blocks of query tokens, and more latents than the window of 64 holds


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def contexts(n=2, seed=0):
    """[n, 1024, 1] contexts in the layout of score.context: the first one has 300 zeros of left padding."""
    g = torch.Generator().manual_seed(seed)
    x = 10.0 + torch.cumsum(torch.randn(n, 1024, 1, generator=g), dim=1)
    x[0, :300] = 0.0
    return x


@pytest.mark.parametrize("case", CASES)
def test_train_head_score(case, tmp_path):
    torch.set_num_threads(1)
    train.main(TINY + CASES[case] + ["--save-dir", str(tmp_path)])
    losses = rows(tmp_path / "t_losses.csv")
    assert len(losses) == 2 and all(math.isfinite(float(r["loss"])) for r in losses)
    for term in (k for k in losses[0] if k.startswith(("l_align", "l_joint"))):   # each horizon has targets
        assert any(float(r[term]) for r in losses)
    backbone_path = str(tmp_path / "t_final.pth")
    train_head.main(["--backbone", backbone_path, "--save-dir", str(tmp_path)] + HEAD)
    assert all(math.isfinite(float(r["loss"])) for r in rows(tmp_path / "h_losses.csv"))
    backbone = M.load_backbone(backbone_path)
    assert isinstance(backbone, M.TimestralBackbone) and backbone.query_tokens == ("--query-tokens" in CASES[case])
    head = train_head.load_head(str(tmp_path / "h_final.pth"), backbone.width)
    forecaster = score.Forecaster(backbone, head, HORIZON, "H", torch.device("cpu"))
    out = forecaster.b4(contexts())
    assert out.shape == (2, len(TB.QUANTILES), HORIZON, 1) and np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()   # the quantiles do not cross


def test_the_score_reads_the_9_paper_levels_of_the_timestral_quantiles():
    head = train_head.make_head("resblock", 32, TB.QUANTILES)
    backbone = M.build_backbone(arch="timestral", width=32, heads=2, encoder_layers=1, forecaster_layers=1).eval()
    forecaster = score.Forecaster(backbone, head.eval(), 32, "H", torch.device("cpu"))
    start = pd.Period("2020-01-01 00:00", freq="h")
    items = [{"target": c[:, 0].numpy(), "start": start} for c in contexts()]
    raw = forecaster.b4(torch.stack([score.context(item) for item in items]))
    for item, forecast, quantiles in zip(items, forecaster.forecasts(items), raw):
        for level in L.QUANTILES:   # the levels of GM-CRPS: exact values, no interpolation
            assert np.array_equal(forecast.quantile(level), quantiles[TB.QUANTILES.index(level), :, 0])
        assert np.array_equal(forecast.mean, quantiles[TB.QUANTILES.index(0.5), :, 0])


# ----------------------------------------------------------------------------- the query tokens

def tiny_backbone(**flags):
    torch.manual_seed(0)
    config = dict(arch="timestral", width=32, heads=2, encoder_layers=2, forecaster_layers=2, dtype="fp32",
                  query_tokens=True, block_size=4)
    return M.build_backbone(**{**config, **flags}).eval()


def latents(model, x):
    """(h [N, T, H], valid [N, T]) of the contexts x [N, 1024, 1]."""
    x_norm = model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    ids = [torch.zeros(len(x), dtype=torch.long)] * 2
    h, _ = model.encode(model.inputs(x_norm, *ids, pad=model.rev_norm.pad_mask), pad)
    return h[:, :, 0], TB.key_validity(pad[:, :, 0])


@torch.no_grad()
def test_the_query_tokens_of_training_are_those_of_the_decode():
    model = tiny_backbone()
    h, valid = latents(model, contexts())
    # Blocks of 3 patches from patch 23: the block [41, 44) reads the patches before 41.
    anchor, active = TB.shifted_blocks(2, 64, 3, 23)
    q = model.queries(h, valid, anchor, active)
    block = model.forecast_block(h[:, :41], valid[:, :41], 3)
    torch.testing.assert_close(q[:, 41:44], block, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_the_copies_of_the_head_are_the_forecasts_of_the_decode():
    model = tiny_backbone()
    h, valid = latents(model, contexts())
    copies = model.query_copies(h, valid, 3)
    for t in (30, 50, 59):
        block = model.forecast_block(h[:, :t + 1], valid[:, :t + 1], 4)
        for j in range(4):
            torch.testing.assert_close(copies[j][:, t], block[:, j], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("query_tokens", [False, True])
@torch.no_grad()
def test_no_forecast_reads_a_later_value(query_tokens):
    model = tiny_backbone(query_tokens=query_tokens)
    x = contexts()
    y = x.clone()
    y[:, 40 * 16:] += torch.randn(2, 1024 - 40 * 16, 1)   # new values from patch 40 on
    h_x, valid = latents(model, x)
    h_y, _ = latents(model, y)
    torch.testing.assert_close(h_y[:, :40], h_x[:, :40])
    if query_tokens:
        copies_x, copies_y = model.query_copies(h_x, valid, 3), model.query_copies(h_y, valid, 3)
        for j in range(4):
            torch.testing.assert_close(copies_y[j][:, :40], copies_x[j][:, :40])
    else:
        torch.testing.assert_close(model.forecaster(h_y, valid)[:, :40], model.forecaster(h_x, valid)[:, :40])


@torch.no_grad()
def test_the_advance_decode_is_b4_up_to_4_patches_then_reads_its_medians():
    model, x = tiny_backbone(), contexts()
    torch.manual_seed(1)
    head = train_head.make_head("resblock", model.width, TB.QUANTILES).eval()
    forecast = lambda x, horizon, decode: score.Forecaster(model, head, horizon, "H", torch.device("cpu"),
                                                           decode).quantiles(x)
    for horizon in (16, 40, 64):   # 1 to 4 patches: one pass
        assert np.array_equal(forecast(x, horizon, "b4"), forecast(x, horizon, "advance"))
    b4, advance = forecast(x, 80, "b4"), forecast(x, 80, "advance")
    torch.testing.assert_close(advance[:, :, :64], b4[:, :, :64])
    assert not np.allclose(advance[:, :, 64:], b4[:, :, 64:])
    # Patch 5 comes from a second pass: B4 on the last 1,024 values, which end with the medians of the patches 1 to 4.
    medians = torch.from_numpy(advance[:, TB.QUANTILES.index(0.5), :64])
    assert np.array_equal(advance[:, :, 64:], forecast(torch.cat([x, medians], dim=1)[:, -1024:], 16, "b4"))


def test_other_models_refuse_the_advance_decode(tmp_path):
    head = tmp_path / "head.pth"
    torch.save(train_head.make_head("resblock", 32, TB.QUANTILES).state_dict(), head)
    models = {"ours": M.build_backbone(width=32, heads=2, encoder_layers=1, forecaster_layers=1),
              "timestral": tiny_backbone(query_tokens=False)}
    for name, model in models.items():
        torch.save(model.state_dict(), tmp_path / f"{name}.pth")
        with pytest.raises(SystemExit, match="--decode advance"):
            score.main(["--backbone", str(tmp_path / f"{name}.pth"), "--head", str(head), "--decode", "advance",
                        "--device", "cpu", "--data", str(tmp_path)])


def test_the_head_targets_of_the_timestral_input_block():
    # A target of copy j at patch t: the values of patch t + 1 + j in the frame of the statistics at the end of
    # patch t, with the asinh. The B4 score inverts this frame at the end of the context.
    norm, x = M.CausalNorm(16), contexts()
    norm(x)
    targets = train_head.copy_targets(norm, x, 2)
    t, j = 30, 2
    loc, scale = norm.mean[1, t * 16 + 15, 0], norm.stdev[1, t * 16 + 15, 0]
    expected = torch.asinh((x[1, (t + 1 + j) * 16:(t + 2 + j) * 16, 0] - loc) / scale)
    values, keep = targets[j]
    torch.testing.assert_close(values[1, t], expected)
    assert bool(keep[1, t].all()) and not bool(keep[0, 16].any())   # patch 17 of row 0 is in the left padding
