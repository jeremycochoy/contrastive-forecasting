"""The windows of --window (#513): rows of 4,096 values, the forecast block of 12.5 % of the patches of a window, and
the head and the B4 score of a backbone of 4,096 values, with the cut of the score context to the last 1,024 values.
The stored numbers of test_numbers.py prove that the default window of 1,024 values keeps the numbers of the code
before the flag. test_timestral.py checks the masks of the query tokens and a pass of the score at 4,096 values. The
models are small and run on the CPU: a test of a shape or of a code path does not need the full width.

The sizes (#534):

- The training step of `trained` reads 2 real rows of 4,096 values, not 2 real rows, 1 composite row and 1 crossfade
  row. SIGReg on the 512 latents of the 2 synthetic rows took most of the CPU time of the step. The real rows have left
  padding. test_the_synthetic_rows_of_4096_values checks the synthetic rows of 4,096 values, and each part of a
  composite row.
- The resblock head of the head step has the hidden width 64 and 1 latent block, not 1,280 and 7 blocks (NarrowHead).
  It runs the same code.
- The tests of the save and of the score read one load of the backbone and of the head (`loaded`).
- test_the_trend_of_a_composite_row_keeps_its_size reads 200 draws, not 2,000: its docstring gives the reason."""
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

DATA = Path(__file__).resolve().parent / "data"
INDEX, CORPUS_ROOT = str(DATA / "index.json.gz"), str(DATA / "corpus")
CORPUS = ["--data-root", CORPUS_ROOT, "--data-index", INDEX]
W = 4096
# 2 real rows of 4,096 values. The series of the corpus have 1,500 values or less, thus each row has left padding.
TINY = ["--arch", "timestral", "--query-tokens", "--window", str(W), "--width", "32", "--heads", "2",
        "--encoder-layers", "1", "--forecaster-layers", "1", "--steps", "1", "--batch-size", "2",
        "--composite-ratio", "0", "--crossfade-ratio", "0", "--seed", "2", "--warmup", "1", "--device", "cpu",
        "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t"] + CORPUS
HEAD = ["--head", "resblock", "--steps", "1", "--batch-size", "4", "--device", "cpu", "--run-name", "h"] + CORPUS
HORIZON = 640   # 40 patches: 2 passes of query tokens (32 + 8)
# The stream fills a shuffle buffer before its first batch. 64 windows of 4,096 values take less time than 4,096, and
# a test of the shapes needs no more.
SHUFFLE = 64


class NarrowHead(train_head.ResBlockHead):
    """The resblock head of make_head with the hidden width 64 and 1 latent block, not 1,280 and 7 blocks. The head of
    1,280 has 1 million weights: its init, its AdamW step and its save take more CPU time than its step. The narrow
    head runs the same code. load_head reads its sizes from the save."""

    def __init__(self, width, hidden=64, blocks=2, *args, **kwargs):
        super().__init__(width, hidden, blocks, *args, **kwargs)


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
    # The training of `trained` has no synthetic row. 6 composite rows of the seed 0 have each part of a composite row:
    # an ARMA part with and without its cumulative sum, a free wave, and no seasonality wave.
    parts, _, _ = data.composite_rows(6, np.random.default_rng(0), window=W)
    for rows, n in ((composite, 2), (arma, 4), (cross, 2), (parts, 6)):
        assert rows.shape == (n, W, 1) and bool(torch.isfinite(rows).all())
    # The rows 2k and 2k + 1 share their values up to a fork in [1,024, 3,072]: [256, 768] at 1,024 values.
    for k in range(2):
        fork = int((arma[2 * k] != arma[2 * k + 1]).view(-1).float().argmax())
        assert W // 4 <= fork <= 3 * W // 4 and torch.equal(arma[2 * k, :fork], arma[2 * k + 1, :fork])


def test_the_trend_of_a_composite_row_keeps_its_size():
    """The slopes have the standard deviation 0.003 * 1,024 / window (timestral-reproduction, composite_slope_std): the
    trend at the end of 4,096 values has the size of the trend at the end of 1,024 values, not 4 times this size.

    200 draws, not 2,000: the 2 windows read the same seeds. A seed gives the same trend at the 2 windows, up to the
    integer breaks: thus the ratio of the 2 standard deviations is 1.0001 with 100, 200 or 2,000 draws. A slope rule of
    window ** -0.9 or 1 / sqrt(window) gives the ratio 1.149 or 2.000, also with 200 or 2,000 draws."""
    end = lambda window: np.std([data.piecewise_trend(np.random.default_rng(i), window)[-1] for i in range(200)])
    assert end(W) == pytest.approx(end(1024), rel=0.1)


# ----------------------------------------------------------------------------- the training, the head and the score

HEAD_ROWS = []   # the shape of the rows of each head step of `trained`


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """The folder of 1 training step of a small Timestral backbone with the query tokens, then of 1 head step."""
    path = tmp_path_factory.mktemp("window")
    torch.set_num_threads(1)
    HEAD_ROWS.clear()   # a worker can set up the fixture again after a test of another file
    normalise = train_head.normalise
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        mp.setattr(train_head, "normalise", lambda b, x: HEAD_ROWS.append(tuple(x.shape)) or normalise(b, x))
        mp.setattr(train_head, "ResBlockHead", NarrowHead)
        train.main(TINY + ["--save-dir", str(path)])
        train_head.main(["--backbone", str(path / "t_final.pth"), "--save-dir", str(path)] + HEAD)
    return path


@pytest.fixture(scope="module")
def loaded(trained):
    """(the backbone, the head) of the saves of `trained`."""
    backbone = M.load_backbone(str(trained / "t_final.pth"))
    return backbone, train_head.load_head(str(trained / "h_final.pth"), backbone.width)


def test_one_training_step_of_4096_values(trained, loaded):
    with open(trained / "t_losses.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and math.isfinite(float(rows[0]["loss"])) and float(rows[0]["l_align"]) > 0
    backbone = loaded[0]   # the save holds the window and the forecast block
    assert (backbone.window, backbone.block_size) == (W // 16, 32)


def test_the_head_reads_rows_of_the_window_of_its_backbone(trained):
    assert HEAD_ROWS == [(4, W, 1)]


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
def test_one_score_pass_of_4096_values(loaded):
    # The context of the window of the backbone. A pass puts up to 32 query tokens after at most the last 224 latents:
    # test_timestral.py checks the passes.
    b4 = forecaster(loaded)
    assert b4.context == W
    out = b4.b4(contexts(2, W))
    assert out.shape == (2, len(TB.QUANTILES), HORIZON, 1) and np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()   # the quantiles do not cross


@torch.no_grad()
def test_the_score_can_cut_the_context_to_the_last_1024_values(loaded):
    start = pd.Period("2020-01-01 00:00", freq="h")
    target = contexts(1, 5000)[0, :, 0].numpy()
    changed = target.copy()
    changed[:5000 - 1024] += 1.0   # a change before the last 1,024 values
    # The medians of the 2 series, in one pass of each forecaster.
    items = [{"target": values, "start": start} for values in (target, changed)]
    medians = lambda b4: [forecast.quantile(0.5) for forecast in b4.forecasts(items)]
    full, cut = forecaster(loaded), forecaster(loaded, 1024)
    assert cut.context == 1024
    assert np.array_equal(*medians(cut))
    assert not np.allclose(*medians(full))


@pytest.mark.parametrize("context, error", [("8192", "1 to 256 patches"), ("1000", "a multiple of 16")])
def test_the_limits_of_the_score_context(trained, tmp_path, context, error):
    with pytest.raises(SystemExit, match=error):
        score.main(["--backbone", str(trained / "t_final.pth"), "--head", str(trained / "h_final.pth"),
                    "--context", context, "--data", str(tmp_path), "--device", "cpu"])


@torch.no_grad()
def test_a_context_shorter_than_a_block_keeps_the_mask_of_the_next_pass(loaded):
    # 16 values: 1 latent of context, then 2 passes of query tokens (32 + 8). The second pass reads the 32 latents of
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
