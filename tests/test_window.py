"""The windows of --window (#513): rows of 4,096 values, the forecast block of 12.5 % of the patches of a window, and
the head and the B4 score of a backbone of a window above the default, with the cut of the score context to the last
1,024 values. The stored numbers of test_numbers.py prove that the default window of 1,024 values keeps the numbers of
the code before the flag. test_timestral.py checks the masks of the query tokens and a pass of the score at 4,096
values. The models are small and run on the CPU: a test of a shape or of a code path does not need the full width.

The training, the head and the score have a window of 2,048 values (RUN), a width of 8 with 1 head, and 1 step (#534):
the smallest power of 2 above the default window of 1,024 values, thus a fault that stops at the default window shows,
and each real row of the corpus has left padding. The tests of the save and of the score read one load of the backbone
and of the head (`loaded`): a load changes no file."""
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
import data  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

DATA = Path(__file__).resolve().parent / "data"
INDEX, CORPUS_ROOT = str(DATA / "index.json.gz"), str(DATA / "corpus")
CORPUS = ["--data-root", CORPUS_ROOT, "--data-index", INDEX]
W = 4096
RUN = 2048   # the window of the training, the head and the score: 128 patches, forecast blocks of 16 patches
# 1 real row, 1 composite row and 1 crossfade row of 2,048 values. The series of the corpus have 1,500 values or
# less, thus each real row has left padding.
TINY = ["--arch", "timestral", "--query-tokens", "--window", str(RUN), "--width", "8", "--heads", "1",
        "--encoder-layers", "1", "--forecaster-layers", "1", "--steps", "1", "--batch-size", "3",
        "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--seed", "2", "--warmup", "1", "--device", "cpu",
        "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t"] + CORPUS
HEAD = ["--head", "resblock", "--steps", "1", "--batch-size", "2", "--device", "cpu", "--run-name", "h"] + CORPUS
HORIZON = 320   # 20 patches: 2 passes of query tokens (16 + 4)
# The stream fills a shuffle buffer before its first batch. 8 windows take less time than 4,096, and a test of the
# shapes needs no more.
SHUFFLE = 8


# ----------------------------------------------------------------------------- the flags

def test_the_window_sets_the_forecast_block():
    # 12.5 % of the patches of a window, the share of Timestral (32 of 256 patches).
    assert train.parse_args([]).window == 1024
    for window, block in ((1024, 8), (W, 32)):
        args = train.parse_args(["--arch", "timestral", "--query-tokens", "--window", str(window)])
        assert (args.window, args.forecast_block) == (window, block)
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--window", str(W), "--forecast-block", "255"])
    assert args.forecast_block == 255


@pytest.mark.parametrize("flags, error", [
    (["--window", str(W)], "needs --arch timestral"),
    (["--arch", "timestral", "--window", "4100"], "a multiple of 16"),
    (["--arch", "timestral", "--window", "16"], "a multiple of 16"),
    (["--arch", "timestral", "--query-tokens", "--window", str(W), "--forecast-block", "256"], "1 to 255 patches")])
def test_the_limits_of_the_window(flags, error, capsys):
    # A window other than 1,024 values needs the Timestral backbone: a save of our backbone does not hold its window.
    # A window is a multiple of 16 values, with 2 patches or more. A forecast block is shorter than the window.
    with pytest.raises(SystemExit):
        train.parse_args(flags)
    assert error in capsys.readouterr().err


# ----------------------------------------------------------------------------- the rows

def test_the_left_padding_of_a_row_of_4096_values(monkeypatch):
    series = np.arange(1.0, 1501.0, dtype=np.float32)
    series[:10] = np.nan   # the missing values before the first value are padding too
    row = data.cut_window(series, 0, W)
    assert row.shape == (W,) and np.isnan(row[:W - 1490]).all() and np.array_equal(row[W - 1490:], series[10:])
    # Each series of the corpus is shorter than the window: a row holds all of its series after the NaN.
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    x, _, _ = next(data.real_batches(8, 0, INDEX, CORPUS_ROOT, window=W))
    real = x.isfinite().sum(dim=1).view(-1)
    assert x.shape == (8, W, 1) and set(real.tolist()) <= {1500, 12, 31, 25}
    assert torch.equal(M.not_observed(x, "timestral").long().argmin(dim=1).view(-1), W - real)
    # The rows of the rules before #518: zeros in place of the NaN.
    old = data.legacy_rows(x)
    assert torch.equal(M.leading_zero_count(old).view(-1), W - real) and torch.equal(old[x.isfinite()], x[x.isfinite()])


def test_the_synthetic_rows_of_4096_values():
    rng = np.random.default_rng(0)
    composite, _, _ = data.composite_rows(2, rng, window=W)
    arma = data.forked_arma_rows(4, rng, window=W)
    cross = data.crossfade_rows(torch.cat([composite, arma]), 2, rng)
    # 6 composite rows of the seed 0 have each part of a composite row: an ARMA part with and without its cumulative
    # sum, a free wave, and no seasonality wave.
    parts, _, _ = data.composite_rows(6, np.random.default_rng(0), window=W)
    for rows, n in ((composite, 2), (arma, 4), (cross, 2), (parts, 6)):
        assert rows.shape == (n, W, 1) and bool(torch.isfinite(rows).all())
    # The rows 2k and 2k + 1 share their values up to a fork in [1,024, 3,072]: [256, 768] at 1,024 values.
    for k in range(2):
        fork = int((arma[2 * k] != arma[2 * k + 1]).view(-1).float().argmax())
        assert W // 4 <= fork <= 3 * W // 4 and torch.equal(arma[2 * k, :fork], arma[2 * k + 1, :fork])


def test_the_trend_of_a_composite_row_keeps_its_size():
    # The slopes have the standard deviation 0.003 * 1,024 / window (timestral-reproduction, composite_slope_std): the
    # trend at the end of 4,096 values has the size of the trend at the end of 1,024 values, not 4 times this size.
    # The seed i gives draw i at both windows: the 2 draws have the same slopes and breaks at the same share of the
    # window. Thus the ratio of the 2 deviations is 1.0001 with 200 draws, as with 2,000, and 1.149 with the exponent
    # 0.9 of the window.
    end = lambda window: np.std([data.piecewise_trend(np.random.default_rng(i), window)[-1] for i in range(200)])
    assert end(W) == pytest.approx(end(1024), rel=0.1)


# ----------------------------------------------------------------------------- the training, the head and the score

HEAD_ROWS = []   # the shape of the rows of each head step of `trained`


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """The folder of 1 training step of a small Timestral backbone of RUN values with the query tokens, then of 1 head
    step."""
    path = tmp_path_factory.mktemp("window")
    torch.set_num_threads(1)
    HEAD_ROWS.clear()   # a worker can set up the fixture again after a test of another file
    normalise = train_head.normalise
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        mp.setattr(train_head, "normalise", lambda b, x: HEAD_ROWS.append(tuple(x.shape)) or normalise(b, x))
        train.main(TINY + ["--save-dir", str(path)])
        train_head.main(["--backbone", str(path / "t_final.pth"), "--save-dir", str(path)] + HEAD)
    return path


@pytest.fixture(scope="module")
def loaded(trained):
    """(the backbone, the head) of the saves of `trained`."""
    backbone = M.load_backbone(str(trained / "t_final.pth"))
    return backbone, train_head.load_head(str(trained / "h_final.pth"), backbone.width)


def test_one_training_step_of_2048_values(trained, loaded):
    with open(trained / "t_losses.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and math.isfinite(float(rows[0]["loss"])) and float(rows[0]["l_align"]) > 0
    backbone = loaded[0]   # the save holds the window and the forecast block
    assert (backbone.window, backbone.block_size) == (RUN // 16, 16)


def test_the_head_reads_rows_of_the_window_of_its_backbone(trained):
    assert HEAD_ROWS == [(2, RUN, 1)]


def contexts(n, window, seed=0):
    """[n, window, 1] random walks. The first one has 300 zeros of left padding."""
    g = torch.Generator().manual_seed(seed)
    x = 10.0 + torch.cumsum(torch.randn(n, window, 1, generator=g), dim=1)
    x[0, :300] = 0.0
    return x


def forecaster(loaded, context=None):
    backbone, head = loaded
    return score.Forecaster(backbone, head, HORIZON, "H", torch.device("cpu"), context)


@torch.no_grad()
def test_one_score_pass_of_2048_values(loaded):
    # The context of the window of the backbone. A pass puts up to 16 query tokens after at most the last 112 latents:
    # test_timestral.py checks the passes.
    b4 = forecaster(loaded)
    assert b4.context == RUN
    out = b4.b4(contexts(2, RUN))
    assert out.shape == (2, len(TB.QUANTILES), HORIZON, 1) and np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()   # the quantiles do not cross


@torch.no_grad()
def test_the_score_can_cut_the_context_to_the_last_1024_values(loaded):
    start = pd.Period("2020-01-01 00:00", freq="h")
    target = contexts(1, 5000)[0, :, 0].numpy()
    changed = target.copy()
    changed[:5000 - 1024] += 1.0   # a change before the last 1,024 values
    median = lambda b4, values: next(b4.forecasts([{"target": values, "start": start}])).quantile(0.5)
    full, cut = forecaster(loaded), forecaster(loaded, 1024)
    assert cut.context == 1024
    assert np.array_equal(median(cut, target), median(cut, changed))
    assert not np.allclose(median(full, target), median(full, changed))


@pytest.mark.parametrize("context, error", [("2064", "1 to 128 patches"), ("1000", "a multiple of 16")])
def test_the_limits_of_the_score_context(trained, tmp_path, context, error):
    # 2,064 values: 1 patch above the window of the backbone, the smallest context that the limit refuses.
    with pytest.raises(SystemExit, match=error):
        score.main(["--backbone", str(trained / "t_final.pth"), "--head", str(trained / "h_final.pth"),
                    "--context", context, "--data", str(tmp_path), "--device", "cpu"])


@torch.no_grad()
def test_a_context_shorter_than_a_block_keeps_the_mask_of_the_next_pass(loaded):
    # 16 values: 1 latent of context, then 2 passes of query tokens (16 + 4). The second pass reads the 16 latents of
    # the first pass: the mask must mark each of them.
    out = forecaster(loaded, 16).b4(contexts(2, 16))
    assert out.shape == (2, len(TB.QUANTILES), HORIZON, 1) and np.isfinite(out).all()


def test_a_resume_refuses_the_scores_of_another_context(trained, tmp_path):
    out = tmp_path / "scores"
    out.mkdir()
    (out / "context.txt").write_text("4096\n")
    with pytest.raises(SystemExit, match="a context of 4096 values, not 1024"):
        score.main(["--backbone", str(trained / "t_final.pth"), "--head", str(trained / "h_final.pth"),
                    "--context", "1024", "--resume", "--out", str(out), "--data", str(tmp_path), "--device", "cpu"])
    score.check_context(str(out), 1024, resume=False)   # a new score of the folder writes its own context
    assert (out / "context.txt").read_text() == "1024\n"
