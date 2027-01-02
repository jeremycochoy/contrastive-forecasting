"""A run on synthetic rows only (#513). When the shares of the synthetic rows fill the batch, a step has 0 real rows:
the GiftEvalPretrain stream does not start, and the crossfade rows blend the forked ARMA rows and the composite rows
of their step. The target mix is the mix of the Timestral run synthetic8h_const (timestral-reproduction#25): at
batch 256, 4 forked ARMA rows, 126 composite rows and 126 crossfade rows of 8,192 values. The tests run on the CPU
with their own data, and no test reads the Hub. The runs have the smallest model that runs the same code (#534): width
8, 1 head, 1 layer in each stack. The model changes no row of data.batches, thus no digest. The resume with 0 real rows
has 4 rows of 4 patches, with forecast blocks of 1 to 2 patches. The resume with real rows keeps the 8 rows of 256
values of its digests."""
import csv
import hashlib
import itertools
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import train  # noqa: E402
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
W = 8192
# The shares of synthetic8h_const: --arma-frac 0.015625 --composite-frac 0.4921875 --crossfade-frac 0.4921875.
TARGET = dict(mix="timestral", arma_ratio=0.015625, composite_ratio=0.4921875, crossfade_ratio=0.4921875, triplets=0)
SHARES = ["--arma-ratio", "0.015625", "--composite-ratio", "0.4921875", "--crossfade-ratio", "0.4921875"]
# A small mix with no real row: 2 forked ARMA rows, 7 composite rows and 7 crossfade rows of 16 rows.
SMALL = dict(TARGET, arma_ratio=0.125, composite_ratio=0.4375, crossfade_ratio=0.4375)
# The flags of the target run: the L_align run with covariates of #518, with no --covariates, at 8,192 values.
RUN = ["--arch", "timestral", "--query-tokens", "--rep-weight", "1", "--rep-positive", "constant",
       "--ema-schedule", "constant"]
TINY = RUN + ["--width", "8", "--heads", "1", "--encoder-layers", "1", "--forecaster-layers", "1",
              "--warmup", "1", "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "1",
              "--run-name", "s"]


def no_stream(mp):
    """Each entry to the GiftEvalPretrain stream and to the Hub stops the test."""
    def stop(*args, **kwargs):
        raise AssertionError("a step with 0 real rows reads GiftEvalPretrain")
    for name in ("real_batches", "real_draw_batches", "load_index", "open_pools", "fetch", "Loader"):
        mp.setattr(data, name, stop)


def digest(tensors):
    """The first 16 hex digits of the SHA-256 of the bytes of the tensors."""
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


@pytest.fixture(scope="module")
def target():
    """The first 2 batches of the target mix at seed 0, made with no access to the stream. The size of the target mix
    is the check: the digest of test_the_rows_are_those_of_timestral_bit_for_bit comes from the code of Timestral at
    this size. The generators of data.batches make the batches with no prefetch thread: the thread makes a third batch
    that no test reads (0.2 s of CPU time). The values are the same. The case of 16 rows of that test reads its 2
    batches through the thread."""
    with pytest.MonkeyPatch.context() as mp:
        no_stream(mp)
        mp.setattr(data, "prefetch", lambda items, depth: iter(items))
        return list(itertools.islice(data.batches(256, **TARGET, seed=0, window=W), 2))


# ----------------------------------------------------------------------------- the rows of a step

def test_the_rows_of_the_target_mix():
    assert data.step_rows(256, **TARGET) == {"real": 0, "arma": 4, "composite": 126, "cross": 126, "triplet": 0}


@pytest.mark.parametrize("batch_size, shares, error", [
    (255, TARGET, "batch size 255: -1 real rows after 4 forked ARMA, 126 composite, 126 crossfade"),
    (256, dict(TARGET, arma_ratio=0.0, composite_ratio=0.0, crossfade_ratio=1.0), "a blend needs 2 rows"),
    (0, dict(TARGET, mix="real"), "A step needs 1 row or more")])
def test_the_error_of_a_mix_that_does_not_fit_in_the_batch(batch_size, shares, error):
    # 4 + 126 + 126 rows do not fit in 255 rows. A crossfade row needs 2 rows of another kind to blend.
    with pytest.raises(ValueError, match=re.escape(error)):
        data.step_rows(batch_size, **shares)


def test_a_step_with_0_real_rows_starts_no_stream_and_reads_no_hub(monkeypatch):
    no_stream(monkeypatch)
    x, freq, seasonality = next(data.batches(16, **SMALL, seed=0, window=256))
    assert x.shape == (16, 256, 1) and freq.shape == seasonality.shape == (16,)


def test_one_batch_of_8192_values(target):
    x, freq, seasonality = target[0]
    assert x.shape == (256, W, 1) and freq.shape == seasonality.shape == (256,)
    assert bool(torch.isfinite(x).all()) and bool((x[:, 0] != 0).all())   # finite, and no left padding
    # Rows 0 to 3: 2 forked pairs. The rows 2k and 2k + 1 share their values up to a fork in [2,048, 6,144].
    for k in range(2):
        fork = int((x[2 * k] != x[2 * k + 1]).view(-1).float().argmax())
        assert W // 4 <= fork <= 3 * W // 4 and torch.equal(x[2 * k, :fork], x[2 * k + 1, :fork])
    # Rows 4 to 129 are the composite rows, with a frequency id. The forked ARMA rows and the crossfade rows have id 0.
    assert bool((freq[4:130] > 0).all()) and not freq[:4].any() and not freq[130:].any()
    # A crossfade row starts on the first value of its first parent, z-scored: a forked ARMA row or a composite row.
    firsts = torch.stack([data.zscore(row)[0, 0] for row in x[:130]])
    assert all(bool((firsts == value).any()) for value in x[130:, 0, 0])


@pytest.mark.parametrize("batch_size, window, shares, expected", [
    (16, 256, SMALL, "6d4756762a8e2215"),
    (256, W, TARGET, "3258e931f9aa029d")])
def test_the_rows_are_those_of_timestral_bit_for_bit(batch_size, window, shares, expected, target, monkeypatch):
    """The digests of the values of the first 2 batches of FracMixLoader of timestral-reproduction c444d80, the code of
    synthetic8h_const, at seed 0 (synthetic seed 10,000), with no mixup. Our synthetic seed [seed + 10,000, 0] gives
    the draws of the seed seed + 10,000."""
    no_stream(monkeypatch)
    batches = target if batch_size == 256 else itertools.islice(data.batches(batch_size, **shares, seed=0,
                                                                             window=window), 2)
    assert digest(x for x, _, _ in batches) == expected


# ----------------------------------------------------------------------------- the run and its resume

def run_and_resume(path, flags, monkeypatch):
    """[(position, digest of the first 2 batches)] of data.batches in 2 steps of a run, then in a resume from its
    save of step 1. Also the 2 losses CSVs. The digest reads 0 in place of each NaN, the layout of the rows before
    #518."""
    calls, batches = [], data.batches

    def spy(*args, **kwargs):
        stream = batches(*args, **kwargs)
        first = list(itertools.islice(stream, 2))
        calls.append((kwargs["position"], digest(t.nan_to_num(0.0) for batch in first for t in batch)))
        return itertools.chain(first, stream)
    monkeypatch.setattr(data, "batches", spy)
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 64)
    common = TINY + flags + ["--steps", "2", "--save-dir", str(path)]
    train.main(common)
    train.main(common + ["--resume", str(path / "s_0k.pth")])
    logs = [list(csv.DictReader((path / f"{name}_losses.csv").read_text().splitlines())) for name in ("s", "s_r2")]
    return calls, logs


def test_a_resume_with_0_real_rows_makes_new_synthetic_rows(tmp_path, monkeypatch):
    """The run reads no real window, thus the count of its synthetic rows (forked ARMA and composite) gives the position
    of its seed: 3 rows after step 1 (2 forked ARMA rows and 1 composite row, the crossfade row does not count). With
    position 0, the resume made the rows of step 1 again."""
    no_stream(monkeypatch)
    calls, logs = run_and_resume(tmp_path, ["--batch-size", "4", "--arma-ratio", "0.5", "--composite-ratio", "0.25",
                                            "--crossfade-ratio", "0.25", "--seed", "0", "--window", "64",
                                            "--forecast-block", "2"], monkeypatch)
    (start, first), (resume, again) = calls
    assert (start, resume) == (0, 3) and first != again
    assert [(r["step"], r["hf_rows_consumed"], r["synth_rows_consumed"]) for log in logs for r in log] == [
        ("1", "0", "3"), ("2", "0", "6"), ("2", "0", "6")]


def test_a_resume_with_real_rows_reads_the_rows_of_before(tmp_path, monkeypatch):
    """The position is the count of the real windows, as before: 4 after step 1. The digests come from the code before
    the change (commit c380ef2b), at the same flags. The series of the corpus have no missing value and no 0. Thus with
    0 in place of NaN, the rows of the rules of Timestral (#518) are the rows of before."""
    calls, _ = run_and_resume(tmp_path, ["--batch-size", "8", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25",
                                         "--seed", "1", "--window", "256"] + CORPUS, monkeypatch)
    assert calls == [(0, "d775364ac9925eca"), (4, "e03cbf1e1b0e8fb9")]


def test_the_target_run_has_no_covariates(capsys):
    """With 0 real rows, each row is a univariate target and a series of its own: --covariates changes no row, no
    loss term and no part of the model. Thus the flag stops the run."""
    args = train.parse_args(RUN + SHARES + ["--window", str(W), "--steps", "320000"])
    assert (args.window, args.forecast_block, args.batch_size, args.mixup_p) == (W, 64, 256, 0.3)
    assert (args.warmup, args.lr, args.schedule, args.ema_schedule) == (10000, 1e-3, "constant", "constant")
    with pytest.raises(SystemExit):
        train.parse_args(RUN + SHARES + ["--window", str(W), "--covariates"])
    assert "--covariates needs real rows" in capsys.readouterr().err
