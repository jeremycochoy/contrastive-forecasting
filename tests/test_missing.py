"""The rules of the values that are not observed (#518): the rules of Timestral for --arch timestral.

NaN marks each value that is not observed: the left padding of a window and each missing value. A forward fill gives
no value: the statistics, the flags of the patch embedding and the loss of the head read the observed values only. A
finite 0 is a value, also at the start of a series. A mixup value and a crossfade value are observed where the 2 rows
are observed. A query token of a row that starts after its series stays active. A save before #518 has no "missing"
key: it keeps the rules of that code. Its head and its score give the numbers of that code. The models are small and
run on the CPU: width 8 and 1 head (#534). The models of the query tokens of a late row have 4 layers in each stack:
the fourth block has the variate attention (timestral_blocks.VARIATE_EVERY). The save before #518 keeps the width 32
and the 2 heads of the numbers of that code."""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

NAN = math.nan
TINY = ["--arch", "timestral", "--query-tokens", "--width", "8", "--heads", "1", "--encoder-layers", "1",
        "--forecaster-layers", "1", "--window", "128", "--forecast-block", "4", "--device", "cpu", "--compile", "false"]


def same(a, b):
    """a and b hold the same values, NaN at the same places."""
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def timestral_model(*flags):
    """A small model of a new run of train.py, with the rules of Timestral."""
    torch.manual_seed(0)
    return train.build(train.parse_args(TINY + list(flags)), torch.device("cpu"))[0]


def walk(n, length, seed=0):
    """[n, length, 1] random walks away from 0."""
    g = torch.Generator().manual_seed(seed)
    return 10.0 + torch.randn(n, length, 1, generator=g).cumsum(1)


# ----------------------------------------------------------------------------- the rows

def test_a_window_keeps_nan_in_place_of_the_missing_values_and_of_the_left_padding():
    """timestral-reproduction gift_pretrain.py, cut_window: the observed mask is False on the padding and on the
    missing values. The forward fill of that code gives values that no statistic, flag or loss reads: thus here they
    stay NaN. A 0 at the start of the series is a value."""
    series = np.array([0.0, 0.0, 3.0, np.nan, np.nan, 5.0, np.inf, 6.0], dtype=np.float32)
    row = data.cut_window(series, 0, 12)
    expected = np.array([NAN] * 4 + [0.0, 0.0, 3.0, NAN, NAN, 5.0, NAN, 6.0], dtype=np.float32)
    np.testing.assert_array_equal(row, expected)
    # The rows of the rules before #518: zeros on the left, also in place of the zeros of the series, and the forward
    # fill.
    old = data.legacy_rows(torch.from_numpy(row)[None, :, None])[0, :, 0]
    assert old.tolist() == [0.0] * 6 + [3.0, 3.0, 3.0, 5.0, 5.0, 6.0]
    assert data.cut_window(np.full(5, np.nan, dtype=np.float32), 0, 12) is None


def test_the_statistics_the_flags_and_the_input_skip_the_missing_values():
    """timestral scaler.py: the causal statistics read the observed values only, and a value that is not observed
    gets 0. timestral model.py, PatchRepresentation: the flags of the missing values come from the observed mask."""
    model = timestral_model()
    x = walk(2, 128)
    x[0, :20] = NAN                              # the left padding
    x[0, 40:45] = NAN                            # missing values inside the series
    x[1, 70:90] = NAN                            # missing values over the end of a patch
    x_norm = model.rev_norm(x)
    norm = model.rev_norm
    assert torch.equal(norm.pad_mask, x.isnan()) and bool(x_norm.isfinite().all())
    assert not x_norm[x.isnan()].any()
    for row, end in ((0, 47), (0, 63), (1, 79), (1, 95), (1, 127)):
        seen = x[row, :end + 1, 0]
        seen = seen[seen.isfinite()].double()
        torch.testing.assert_close(norm.mean[row, end, 0].double(), seen.mean(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(norm.stdev[row, end, 0].double(), seen.std(), rtol=1e-6, atol=1e-6)
    flags = model.inputs(x_norm, None, None, pad=norm.pad_mask)[..., 16:]
    same(flags.permute(0, 1, 3, 2).reshape(2, 128, 1), x.isnan().float())


def test_the_gru_patch_embedding_reads_the_flags_of_the_missing_values():
    """--patch-embedding gru in the Timestral backbone: each step of the GRU reads a value and its flag, and the skip
    reads the values and the flags, as the Timestral patch embedding does. Thus a missing value (0 after the norm) and
    a value 0 give another e. The GRU of our paper backbone keeps 1 input for each step."""
    model = timestral_model("--patch-embedding", "gru")
    encoder, W = model.transformer.input_to_latent, model.W
    assert isinstance(encoder, M.GRUEncoder) and encoder.gru.input_size == 2 and encoder.skip.in_features == 2 * W
    x = walk(1, 128)
    x[0, 40:45] = NAN                            # missing values inside patch 2
    x_norm = model.rev_norm(x)
    inputs = model.inputs(x_norm, None, None, pad=model.rev_norm.pad_mask)
    assert inputs.shape == (1, 128 // W, 1, 2 * W)
    steps = encoder.steps(inputs)
    same(steps[..., 0], x_norm[0, :, 0].reshape(-1, W))
    same(steps[..., 1], x.isnan()[0, :, 0].reshape(-1, W).float())
    no_flags = inputs.clone()
    no_flags[..., W:] = 0.0
    with torch.no_grad():
        moved = (encoder(inputs) - encoder(no_flags)).abs().amax(dim=-1)[0, :, 0]
    assert float(moved[2]) > 1e-4 and float(moved[[0, 1, 3, 4, 5, 6, 7]].max()) == 0.0
    paper = M.GRUEncoder(W, 32)
    assert paper.gru.input_size == 1 and paper.skip.in_features == W and paper.steps(x_norm.reshape(1, -1, 1, W)).shape[-1] == 1


def test_a_series_that_starts_with_zeros_has_no_padding():
    """A finite 0 is a value, also at the start of a series: only the left padding of the window is padding."""
    model = timestral_model()
    x = walk(1, 128)
    x[0, :16] = NAN                              # 1 patch of left padding
    x[0, 16:40] = 0.0                            # the series starts with 24 zeros
    model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)[:, :, 0]
    assert torch.equal(model.rev_norm.pad_mask[0, :, 0], torch.arange(128) < 16)
    assert pad[0].tolist() == [True] + [False] * 7 and int(TB.first_real(pad)[0]) == 1
    assert float(model.rev_norm.mean[0, 31, 0]) == 0.0
    assert float(model.rev_norm.stdev[0, 31, 0]) == pytest.approx(TB.MIN_SCALE)   # the zeros of patch 1 only


# ----------------------------------------------------------------------------- the mixup and the crossfade

def test_the_mixup_misses_each_value_that_one_row_misses():
    """timestral-reproduction data.py, mix_values: a mixed value is observed where the 2 rows are observed. A 0 at
    the start of a series is a value of the blend. The rules before #518 keep the longer left padding at 0."""
    x = torch.tensor([[0.0, 0.0, 1.0, 2.0, NAN, 3.0], [NAN, 5.0, 6.0, 7.0, 8.0, 9.0]]).unsqueeze(-1)
    model, ids = timestral_model(), torch.zeros(2, dtype=torch.long)
    torch.manual_seed(0)
    mixed = train.mixup(x, ids, ids, model, 1.0)[0]
    torch.manual_seed(0)                         # the draws of the mixup again: a = 0.435, the 2 rows swap
    torch.rand(())
    a = float(torch.distributions.Beta(train.MIXUP_ALPHA, train.MIXUP_ALPHA).sample())
    partner = torch.randperm(2)
    assert partner.tolist() == [1, 0] and 0.1 < a < 0.9
    same(mixed, a * x + (1 - a) * x[partner])
    assert mixed.isnan().view(-1).tolist() == [True, False, False, False, True, False] * 2
    assert float(mixed[0, 1, 0]) == pytest.approx((1 - a) * 5.0)   # the 0 of row 0 is a value
    old = data.legacy_rows(x)
    model.missing = "zeros"
    torch.manual_seed(0)
    same(train.mixup(old, ids, ids, model, 1.0)[0], M.zero_union_padding(a * old + (1 - a) * old[partner], old,
                                                                          old[partner]))


def test_the_crossfade_misses_each_value_that_one_parent_misses():
    """timestral-reproduction synthetic_crossfade.py, triplet_observed: the blend C is observed where the parents A
    and B are observed. A parent is z-scored over its observed values: NaN stays NaN."""
    rows = walk(2, 256)
    rows[0, :30] = NAN
    rows[0, 100:120] = NAN
    rows[1, 200:210] = NAN
    rows[1, 30:40] = 0.0                                              # zeros: values
    triplet = data.triplet_rows(rows, 1, np.random.default_rng(0))
    ia = 0 if triplet[0].isnan().sum() == 50 else 1
    a, b, c = triplet[ia], triplet[1 - ia], triplet[2]
    assert torch.equal(a.isnan(), rows[0].isnan()) and torch.equal(b.isnan(), rows[1].isnan())
    assert torch.equal(c.isnan(), rows[0].isnan() | rows[1].isnan())
    seen = a[a.isfinite()].double()
    assert abs(float(seen.mean())) < 1e-5 and abs(float(seen.std(unbiased=False)) - 1.0) < 1e-5
    blends = data.crossfade_rows(rows, 4, np.random.default_rng(1))
    assert all(torch.equal(row.isnan(), rows[0].isnan() | rows[1].isnan()) for row in blends)


# ----------------------------------------------------------------------------- the head and the score

def test_the_head_loss_reads_the_observed_values_only():
    """timestral-reproduction dhf.py, score_weights: a target is an observed value, and its frame holds an observed
    value of its row. The frame of a block is the end of the patch before it."""
    model = timestral_model()
    norm, x = model.rev_norm, walk(2, 128)
    x[0, :20] = NAN
    x[0, 50:60] = NAN
    x[1, :70] = NAN                              # starts in patch 4
    norm(x)
    anchor, active = TB.shifted_blocks(2, 8, 4, 2)    # the blocks [2, 6) and [6, 8)
    active[:, :2] = False
    values, keep = train_head.query_targets(norm, x, None, None, anchor, active)
    observed = ~x.isnan().view(2, 8, 16)
    framed = lambda first: (torch.arange(8) >= 2) & (anchor[0] - 1 >= first)    # the frame holds a value of the row
    assert torch.equal(keep[0], observed[0] & framed(1)[:, None]) and bool(values.isfinite().all())
    assert torch.equal(keep[1], observed[1] & framed(4)[:, None]) and not keep[1, :6].any()
    for j in (0, 1):
        values, keep = train_head.frame_targets(norm, x, j)
        for row, first in ((0, 1), (1, 4)):
            assert torch.equal(keep[row], observed[row, 1 + j:] & (torch.arange(7 - j) >= first)[:, None])
        assert bool(values.isfinite().all()) and not values[~keep].any()


def test_the_score_reads_a_context_with_the_rules_of_training():
    """A context of the score has the layout of a row of training: NaN on the left of a short series and in place of a
    missing value. The B4 pass reads the observed values only."""
    values = np.array([0.0, 2.0, np.nan, 4.0, np.inf, 6.0] * 10, dtype=np.float32)
    context = score.context_values(values, 128, "timestral")[:, 0]
    same(context, torch.from_numpy(data.cut_window(values, 0, 128)))
    assert context.isnan().sum() == 128 - 60 + 20 and float(context[68]) == 0.0
    old = score.context_values(values, 128, "zeros")[:, 0]
    assert float(old[68]) == 0.0 and float(old[70]) == 2.0 and not old[:68].any()   # the forward fill, zeros
    backbone = timestral_model().eval()
    head = train_head.make_head("resblock", backbone.width, TB.QUANTILES).eval()
    forecaster = score.Forecaster(backbone, head, 40, "H", torch.device("cpu"))
    start = pd.Period("2020-01-01 00:00", freq="h")
    items = [{"target": values, "start": start}, {"target": values[::-1].copy(), "start": start}]
    with torch.no_grad():
        out = forecaster.b4(torch.stack([score.context(item, 128, "timestral") for item in items]))
    assert np.isfinite(out).all() and torch.equal(backbone.rev_norm.pad_mask[0, :, 0], context.isnan())


# ----------------------------------------------------------------------------- the query tokens

def late_rows(missing, late_queries=None):
    """(h, pad [3, 8], series) of a series of a target from patch 0 and a target from patch 5, and a third row of its
    own. The padding: NaN, or zeros with the rules before #518."""
    torch.manual_seed(0)
    model = M.TimestralBackbone(width=8, heads=1, encoder_layers=4, forecaster_layers=4, query_tokens=True,
                                block_size=4, window=8, dtype="fp32", missing=missing,
                                late_queries=late_queries).eval()
    x = walk(3, 128)
    x[1, :80] = NAN if missing == "timestral" else 0.0
    x_norm = model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    h = model.encode(model.inputs(x_norm, None, None, pad=model.rev_norm.pad_mask), pad,
                     series=M.Series(torch.tensor([0, 0, 1]), torch.tensor([0, 0, 0]), "cpu"))[0]
    return model, h[:, :, 0], pad[:, :, 0], M.Series(torch.tensor([0, 0, 1]), torch.tensor([0, 0, 0]), "cpu")


@pytest.fixture(scope="module")
def late():
    """late_rows of the 3 rules: {"on": the rules of Timestral with late_queries "on", "off": the rules of Timestral
    with the default "off", "zeros": the rules before #518}. The tests read the models and do not change them."""
    return {"on": late_rows("timestral", "on"), "off": late_rows("timestral"), "zeros": late_rows("zeros")}


def test_a_query_token_of_a_row_that_starts_after_its_series_stays_active(late):
    """timestral-reproduction dhf.py: the blocks of a series start after its first observed patch, and each query
    token of a block is active. Its loss reads the observed values after the first observed patch of its row
    (score_weights), and the variate attention reads it (timestral masks.py, build_two_stream_variate_mask). The rules
    before #518 turn off a query token that reads no valid key of its row before its block (TB.reading_queries)."""
    model, h, pad, series = late["on"]
    torch.manual_seed(0)
    _, anchor, active = model.tiled_queries(h, pad, series=series)
    assert torch.equal(active[1], active[0]) and active[1].tolist() == [False] + [True] * 7
    B, T, H = 3, 8, h.shape[-1]
    torch.manual_seed(0)                         # the same blocks
    _, no_forecast = train.query_forecasts(model, h.reshape(B, 1, T, H).transpose(1, 2), pad[:, :, None], None,
                                           series)
    assert torch.equal(no_forecast[1, :, 0], torch.cat([~active[1, 1:], torch.ones(1, dtype=torch.bool)]))
    model, h, pad, series = late["zeros"]
    torch.manual_seed(0)
    _, old_anchor, old_active = model.tiled_queries(h, pad, series=series)
    assert torch.equal(old_anchor, anchor) and torch.equal(old_active[1], active[1] & (anchor[1] > 5))


def test_late_queries_off_keeps_the_rule_of_the_incident_with_the_rules_of_timestral(late):
    """late_queries "off" (the default) with the rules of Timestral for the missing values: the query tokens of the
    late row are off as with the rules before #518 (the incident of 2026-12-10), and the save keeps the setting."""
    model, h, pad, series = late["on"]
    torch.manual_seed(0)
    _, anchor, active = model.tiled_queries(h, pad, series=series)
    model, h, pad, series = late["off"]
    torch.manual_seed(0)
    _, off_anchor, off_active = model.tiled_queries(h, pad, series=series)
    assert torch.equal(off_anchor, anchor) and torch.equal(off_active[1], active[1] & (anchor[1] > 5))
    assert M.config_of(model.state_dict())["late_queries"] == "off"


def test_the_score_pass_reads_each_query_token_in_the_variate_attention(late, monkeypatch):
    """forecast_block: with late_queries "on" (the rule of Timestral), the variate attention reads the query tokens of
    a row with no valid key. "off" (the default) and the rules before #518 read them only when their row has a valid
    key."""
    models = [late[rule][:2] for rule in ("on", "off", "zeros")]
    seen, variate_mask = [], M.TimestralBackbone.variate_mask
    monkeypatch.setattr(M.TimestralBackbone, "variate_mask", staticmethod(
        lambda series, valid, n_query=0, query_keys=None: seen.append(query_keys) or variate_mask(
            series, valid, n_query, query_keys)))
    valid = torch.tensor([[True] * 4, [False] * 4])
    for model, h in models:
        with torch.no_grad():
            model.forecast_block(h[:2, :4], valid, 2, M.Series(torch.tensor([0, 0]), torch.tensor([0, 0]), "cpu"))
    assert seen[0] is None and seen[1].tolist() == seen[2].tolist() == [[True, True], [False, False]]


# ----------------------------------------------------------------------------- the EWMA of our blocks

def test_the_ewma_reads_the_observed_values_only():
    """--norm ewma with the rules of Timestral: the EWMA reads the observed values only, in their order. Thus its
    statistics at the k-th observed value are those of the code before #518 at the k-th value of the same values with
    the left padding only."""
    x = walk(2, 256)
    x[0, :40] = NAN
    x[0, 100:130] = NAN
    x[1, 7:9] = NAN
    norm, old = M.EWMNorm(patch_size=32, missing="timestral"), M.EWMNorm(patch_size=32)
    x_norm = norm(x)
    assert torch.equal(norm.pad_mask, x.isnan()) and bool(x_norm.isfinite().all()) and not x_norm[x.isnan()].any()
    for row in range(2):
        seen = x[row, :, 0][x[row, :, 0].isfinite()]
        packed = torch.cat([torch.zeros(256 - len(seen)), seen]).view(1, 256, 1)
        old(packed)
        at = x[row, :, 0].isfinite()
        assert torch.equal(norm.mean[row, at, 0], old.mean[0, 256 - len(seen):, 0])
        assert torch.equal(norm.stdev[row, at, 0], old.stdev[0, 256 - len(seen):, 0])
        count = at.cumsum(0)
        assert torch.equal(norm.start_mask[row, :, 0], count <= 32)


# ----------------------------------------------------------------------------- a save before #518

def a_series(seed, length, zeros=0, missing=0.0):
    rng = np.random.default_rng(seed)
    s = (10.0 + rng.standard_normal(length).cumsum()).astype(np.float32)
    s[rng.random(length) < missing] = np.nan
    s[:zeros] = 0.0
    return s


def write_corpus(root):
    """(index, root, the series): 4 hourly series with missing values and leading zeros, in the layout of
    GiftEvalPretrain."""
    rows = [a_series(1, 300, zeros=40, missing=0.2), a_series(2, 90, missing=0.1), a_series(3, 400, zeros=7),
            a_series(4, 250, missing=0.3)]
    schema = pa.schema([("target", pa.list_(pa.float32()))])
    (root / "src").mkdir(parents=True)
    path = root / "src" / "data.arrow"
    with pa.ipc.new_stream(str(path), schema) as writer:
        writer.write_batch(pa.record_batch([pa.array([r.tolist() for r in rows], type=schema.field(0).type)],
                                           schema=schema))
    source = {"freq": "H", "weight": 1.0, "uniform": False, "rows": len(rows), "target_dim": 1, "cov_dim": 0,
              "files": [["src/data.arrow", 0]], "batches": [[0, 0, path.stat().st_size, len(rows)]]}
    with gzip.open(root / "index.json.gz", "wt") as f:
        json.dump({"revision": None, "max_dim": 128, "sources": {"src": source}}, f)
    return str(root / "index.json.gz"), str(root), rows


# The numbers of the code before #518 (commit 3931095a): 3 head steps on write_corpus, then the B4 medians of its 4
# series (sum, first value), with the save of old_save. A save before #518 has this arch_config, with no key "missing".
OLD = {"head_losses": [0.6384173631668091, 0.5756105184555054, 0.4556802809238434],
       "median_sums": [-519.5457100868225, 420.4458646774292, 827.5560855865479, 677.8231430053711],
       "median_first": [-11.373574256896973, 11.394797325134277, 20.686487197875977, 22.05675506591797]}
OLD_CONFIG = ('{"arch": "timestral", "width": 32, "heads": 2, "encoder_layers": 1, "forecaster_layers": 1, "patch": 16, '
              '"patch_embedding": "timestral", "dropout": 0.0, "dropkey": 0.0, "conv": 3, "sphere": false, "norm": '
              '"timestral", "labels": false, "query_tokens": true, "block_size": 4, "qk_norm": false, "attn_out_norm": '
              'false, "block_norm": "rms", "ffn": "swiglu", "window": 8}')


def old_save(path, missing="zeros"):
    """A save of a small backbone with the query tokens. With "zeros", it is the save of the code before #518."""
    torch.manual_seed(0)
    backbone = M.build_backbone(arch="timestral", width=32, heads=2, encoder_layers=1, forecaster_layers=1,
                                query_tokens=True, block_size=4, window=8, dtype="fp32", missing=missing)
    torch.save(backbone.state_dict(), path)
    return path


def head_and_score(save, corpus, folder, monkeypatch):
    """The numbers of OLD for the save ``save``."""
    index, root, rows = corpus
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 16)
    torch.set_num_threads(1)
    train_head.main(["--backbone", str(save), "--steps", "3", "--batch-size", "4", "--device", "cpu", "--run-name",
                     "h", "--save-dir", str(folder), "--compile", "false", "--data-root", root, "--data-index", index])
    with open(folder / "h_losses.csv") as f:
        losses = [float(r["loss"]) for r in csv.DictReader(f)]
    backbone = M.load_backbone(str(save))
    head = train_head.load_head(str(folder / "h_final.pth"), backbone.width)
    forecaster = score.Forecaster(backbone, head, 40, "H", torch.device("cpu"), decode="ours")
    start = pd.Period("2020-01-01 00:00", freq="h")
    medians = [next(forecaster.forecasts([{"target": r, "start": start}])).quantile(0.5) for r in rows]
    return {"head_losses": losses, "median_sums": [float(np.sum(m)) for m in medians],
            "median_first": [float(m[0]) for m in medians]}


def close(numbers, expected, rel):
    return all(math.isclose(a, b, rel_tol=rel) for key in expected for a, b in zip(numbers[key], expected[key]))


def test_a_save_before_518_trains_its_head_and_scores_as_before(tmp_path, monkeypatch):
    """A save with no key "missing" loads with the rules before #518. Its head reads the rows of that code
    (data.legacy_rows), and its score reads the contexts of that code. The head losses and the B4 medians are those of
    the code before #518, on series with missing values and leading zeros. With the rules of Timestral, the same
    weights give other numbers: thus the rules of the save make the numbers."""
    corpus = write_corpus(tmp_path / "corpus")
    save = old_save(tmp_path / "old.pth")
    assert bytes(torch.load(save)["arch_config"].tolist()).decode() == OLD_CONFIG
    assert M.load_backbone(str(save)).missing == "zeros"
    (tmp_path / "old").mkdir()
    assert close(head_and_score(save, corpus, tmp_path / "old", monkeypatch), OLD, 5e-5)
    new = old_save(tmp_path / "new.pth", "timestral")
    assert M.load_backbone(str(new)).missing == "timestral"
    (tmp_path / "new").mkdir()
    numbers = head_and_score(new, corpus, tmp_path / "new", monkeypatch)
    moved = lambda key: [not math.isclose(a, b, rel_tol=1e-3) for a, b in zip(numbers[key], OLD[key])]
    assert all(moved("head_losses"))
    assert moved("median_sums") == [True, True, False, True]   # the context of series 2 has no NaN and no 0


SAVE = TINY + ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--steps", "1",
               "--warmup", "1", "--log-every", "1", "--save-every", "1000", "--save-at", "1", "--run-name", "r",
               "--data-root", str(ROOT / "tests" / "data" / "corpus"), "--data-index",
               str(ROOT / "tests" / "data" / "index.json.gz")]


def test_a_resume_keeps_the_rules_of_its_save(tmp_path, monkeypatch):
    """A new run gets the rules of Timestral. A --resume of a save before #518 keeps the rules of that code: its rows,
    its model and its next saves. An --init-from of such a save starts a new run: the rules of Timestral."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 64)
    rules, batches = [], data.batches
    monkeypatch.setattr(data, "batches", lambda *a, **k: rules.append(k["missing"]) or batches(*a, **k))
    train.main(SAVE + ["--save-dir", str(tmp_path)])
    first = tmp_path / "r_0k.pth"
    state = torch.load(first)
    assert json.loads(bytes(state["arch_config"].tolist()).decode())["missing"] == "timestral"
    config = json.loads(bytes(state["arch_config"].tolist()).decode())
    del config["missing"], config["late_queries"]            # the save of the code before #518
    state["arch_config"] = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
    torch.save(state, first)
    train.main(SAVE + ["--save-dir", str(tmp_path), "--steps", "2", "--resume", str(first)])
    assert M.load_backbone(str(tmp_path / "r_r2_final.pth")).missing == "zeros"
    train.main(SAVE + ["--save-dir", str(tmp_path), "--run-name", "i", "--init-from", str(first)])
    assert M.load_backbone(str(tmp_path / "i_final.pth")).missing == "timestral"
    assert rules == ["timestral", "zeros", "timestral"]
