"""#489: the data mix of the Timestral composite run in the cf trainer.

A step of `--synth-kind composite --mix-ratio 0.1 --crossfade-ratio 0.1
--crossfade-parents all` holds real rows, then composite rows, then crossfade
rows. The tests check the rows, their length, their trend slope, the parents of
the crossfade rows, the labels, the padding and the seed of a resumed leg. They
also check that each older path gives the batches of before.

Each test makes its own rows. No test reads a stream from Hugging Face.
"""
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataloader import (PrefetchIterator, create_mixed_composite_dataloader,
                            create_mixed_forked_arma_dataloader)
from src.norm import leading_zero_count
from src.synthetic_composite import composite_slope_std, generate_composite_batch
from src.synthetic_crossfade import (generate_crossfade_batch,
                                     generate_crossfade_triplets)
from src.synthetic_forked_arma import generate_forked_arma_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PY = (REPO_ROOT / "experiments" / "2026-04-27_freq-embedding" / "scripts"
            / "train.py")
WINDOW, PAD, SEED = 1024, 200, 11


def real_windows(n, window=WINDOW, pad=PAD, seed=0):
    """``n`` windows of random values, with ``pad`` zeros on the left."""
    x = np.random.default_rng(seed).standard_normal((n, window, 1)) + 3.0
    x[:, :pad] = 0.0
    return torch.from_numpy(x.astype(np.float32))


class RealRows:
    """A stand-in for the GiftEvalPretrain stream: 3 batches of real windows,
    each with its frequency ids and seasonality ids (7 and 4)."""

    def __init__(self, batch_size, emit_labels, window=WINDOW, pad=PAD):
        self.batch_size, self.emit_labels = batch_size, emit_labels
        self.window, self.pad = window, pad

    def batches(self):
        return [real_windows(self.batch_size, self.window, self.pad, seed)
                for seed in range(3)]

    def __iter__(self):
        n = self.batch_size
        for x in self.batches():
            yield ((x, torch.full((n,), 7), torch.full((n,), 4))
                   if self.emit_labels else x)


def composite_mix(batch_size=256, mix=0.1, cross=0.1, seed=SEED, labels=True,
                  real=RealRows, **kwargs):
    """The loader of the mix. ``kwargs`` go to the real rows."""
    return create_mixed_composite_dataloader(
        repo_id=None, batch_size=batch_size, C=1, mix_ratio=mix, T_raw=4096,
        seed=seed, emit_freq_ids=labels, crossfade_ratio=cross,
        zero_padding=True,
        real_rows=lambda n, emit: real(n, emit, **kwargs))


def first(loader):
    return next(iter(loader))


# ── The slope of the trend ───────────────────────────────────────────────────

@pytest.mark.parametrize("window, slope", [(1024, 0.003), (8192, 0.000375)])
def test_the_slope_follows_the_window(window, slope):
    assert composite_slope_std(window) == slope


# ── The rows of a step ───────────────────────────────────────────────────────

def test_a_step_of_256_rows_holds_204_real_26_composite_and_26_crossfade_rows():
    x, freq, seas = first(composite_mix())
    assert x.shape == (256, WINDOW, 1) and x.dtype == torch.float32
    real, rest = RealRows(204, True).batches()[0], x[204:]
    assert torch.equal(x[:204], real)
    rows = expected_rows(real, 26, 26, np.random.default_rng(SEED))
    assert torch.equal(rest, torch.cat(rows[:2]))


def expected_rows(real, composite, crossfade, rng):
    """``(composite rows, crossfade rows, composite labels)`` of a step, by
    the generators in the sequence of Timestral."""
    x_comp, freq, seas = generate_composite_batch(
        composite, T_raw=real.shape[1], C=1, rng=rng, return_labels=True,
        slope_std=composite_slope_std(real.shape[1]))
    x_cross = generate_crossfade_batch(torch.cat([real, x_comp]), crossfade,
                                       rng=rng, zero_padding=True)
    return x_comp, x_cross, (freq, seas)


def test_each_batch_continues_the_draws_of_the_one_before():
    rng = np.random.default_rng(SEED)
    for (x, _, _), real in zip(composite_mix(), RealRows(204, True).batches()):
        rows = expected_rows(real, 26, 26, rng)
        assert torch.equal(x, torch.cat([real, *rows[:2]]))


@pytest.mark.parametrize("window", [512, 1024, 2048])
def test_the_synthetic_rows_have_the_length_of_the_real_windows(window):
    """The slope also follows this length. --t-raw (4096 here) has no effect."""
    x, _, _ = first(composite_mix(20, 0.2, 0.2, window=window))
    assert x.shape == (20, window, 1)
    real = RealRows(12, True, window).batches()[0]
    rows = expected_rows(real, 4, 4, np.random.default_rng(SEED))
    assert torch.equal(x[12:], torch.cat(rows[:2]))


def test_the_composite_flags_reach_the_generator():
    loader = create_mixed_composite_dataloader(
        repo_id=None, batch_size=20, C=1, mix_ratio=0.2, seed=SEED,
        crossfade_ratio=0.2, synth_kwargs={"enable_pulse": True},
        real_rows=RealRows)
    want = generate_composite_batch(
        4, T_raw=WINDOW, C=1, rng=np.random.default_rng(SEED),
        enable_pulse=True, slope_std=composite_slope_std(WINDOW))
    assert torch.equal(first(loader)[12:16], want)


def test_a_step_with_no_labels_gives_the_same_values():
    assert torch.equal(first(composite_mix(labels=False)), first(composite_mix())[0])


@pytest.mark.parametrize("batch, mix, cross", [(4, 0.5, 0.5), (2, 0.0, 0.5),
                                               (4, 0.75, 0.5), (8, 0.1, 1.5)])
def test_a_step_with_no_real_row_or_no_2_parents_is_refused(batch, mix, cross):
    with pytest.raises(ValueError):
        composite_mix(batch, mix, cross)


# ── The parents of the crossfade rows ────────────────────────────────────────

class ConstantRows(RealRows):
    """Real windows of one value. A z-score keeps such a window, so a blend of
    2 of them is this value too."""

    def batches(self):
        return [torch.full((self.batch_size, self.window, 1), 5.0)] * 3


def crossfade_kinds(x, real, cross):
    """For each crossfade row, if it is a blend of 2 real rows: the value 5,
    with the rounding of the blend."""
    return [bool(((row - 5.0).abs() < 1e-4).all()) for row in x[real:][-cross:]]


def test_a_parent_of_a_crossfade_row_can_be_a_composite_row():
    x, _, _ = first(composite_mix(100, 0.2, 0.3, real=ConstantRows))
    of_2_real_rows = crossfade_kinds(x, 50, 30)
    assert any(of_2_real_rows) and not all(of_2_real_rows)


def test_with_no_composite_row_each_parent_is_a_real_row():
    x, _, _ = first(composite_mix(100, 0.0, 0.3, real=ConstantRows))
    assert all(crossfade_kinds(x, 70, 30))


def test_a_crossfade_row_never_blends_a_crossfade_row():
    """One real row and one composite row: each blend has these 2 parents."""
    loader = composite_mix(12, 1 / 12, 10 / 12, real=RealRows)
    x, _, _ = first(loader)
    rows = expected_rows(RealRows(1, True).batches()[0], 1, 10,
                         np.random.default_rng(SEED))
    assert torch.equal(x[2:], rows[1])


# ── The labels ───────────────────────────────────────────────────────────────

def test_the_labels_are_those_of_the_stream_of_the_generator_and_0():
    x, freq, seas = first(composite_mix())
    _, _, (freq_comp, seas_comp) = expected_rows(
        RealRows(204, True).batches()[0], 26, 26, np.random.default_rng(SEED))
    for ids, real, composite in ((freq, 7, freq_comp), (seas, 4, seas_comp)):
        assert ids.dtype == torch.int64 and ids.shape == (256,)
        assert (ids[:204] == real).all()
        assert torch.equal(ids[204:230], composite)
        assert (ids[230:] == 0).all()
    assert (freq_comp > 0).all() and len(seas_comp.unique()) > 1


def test_real_rows_with_a_source_id_take_the_labels_of_the_source():
    """The HF bundles give source ids in place of the 2 label columns."""
    from src.freq_embedding import SOURCE_ID_TO_LABELS
    sid = max(SOURCE_ID_TO_LABELS)

    class SourceRows(RealRows):
        def __iter__(self):
            for x in self.batches():
                yield x, torch.full((self.batch_size,), sid)

    _, freq, seas = first(composite_mix(real=SourceRows))
    assert (int(freq[0]), int(seas[0])) == SOURCE_ID_TO_LABELS[sid]


# ── The padding ──────────────────────────────────────────────────────────────

def test_the_zero_padding_of_the_real_parents_stays_0():
    """A composite parent has no padding. So a blend has 0 or PAD leading
    zeros: the longer padding of its 2 parents."""
    x, _, _ = first(composite_mix(100, 0.3, 0.4))
    zeros = leading_zero_count(x[60:]).flatten().int().tolist()
    assert set(zeros) == {0, PAD}
    assert (leading_zero_count(x[30:60]) == 0).all()      # the composite rows


class ZeroRows(RealRows):
    """Real windows of 0: the stream holds some, and each one is all padding."""

    def batches(self):
        return [torch.zeros(self.batch_size, self.window, 1)] * 3


def test_a_blend_with_a_parent_of_0_is_0():
    """The longer padding of its 2 parents is the full row (#421), as in Timestral. The trainer
    reads such a row as padding (test_an_all_zero_series_stays_zero_without_nan of
    tests/test_419_gift_pretrain.py)."""
    x, _, _ = first(composite_mix(100, 0.3, 0.4, real=ZeroRows))
    zero = [bool((row == 0).all()) for row in x[60:]]
    assert any(zero) and not all(zero)
    assert not (x[30:60] == 0).all(dim=1).any()           # the composite rows


# ── The loader ───────────────────────────────────────────────────────────────

def test_a_thread_makes_the_batches_ahead_of_the_trainer():
    assert isinstance(composite_mix(), PrefetchIterator)


def test_a_second_pass_gives_the_batches_again():
    loader = composite_mix(20, 0.2, 0.2)
    one, two = ([x for x, _, _ in loader] for _ in range(2))
    assert len(one) == 3 and all(torch.equal(a, b) for a, b in zip(one, two))


# ── An error in the thread that makes the batches ────────────────────────────

class DyingRows(RealRows):
    """Real rows that fail after their first batch."""

    def __iter__(self):
        yield next(super().__iter__())
        raise RuntimeError("the stream failed")


class DyingStream(DyingRows):
    """The same rows behind a thread, as the GiftEvalPretrain stream."""

    def __iter__(self):
        return iter(PrefetchIterator(DyingRows(self.batch_size, self.emit_labels)))


def outcome_of(call, seconds=60):
    """The error of ``call``, or None. It fails when the call does not end: a trainer would
    then wait for ever, and the supervisor would not start it again."""
    done = []

    def run():
        try:
            call()
            done.append(None)
        except Exception as error:
            done.append(error)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert done, f"no batch and no error in {seconds} s"
    return done[0]


@pytest.mark.parametrize("rows", [DyingRows, DyingStream])
def test_an_error_of_the_real_rows_raises_in_the_trainer(rows):
    batches = iter(composite_mix(real=rows))
    assert outcome_of(lambda: next(batches)) is None       # the batch before the error
    error = outcome_of(lambda: next(batches))
    assert isinstance(error, RuntimeError) and str(error) == "the stream failed"


@pytest.mark.parametrize("module, name", [
    ("src.synthetic_composite", "generate_composite_batch"),
    ("src.synthetic_crossfade", "generate_crossfade_batch")])
def test_an_error_of_a_generator_raises_in_the_trainer(monkeypatch, module, name):
    def fail(*args, **kwargs):
        raise FloatingPointError("the generator failed")
    monkeypatch.setattr(sys.modules[module], name, fail)
    error = outcome_of(lambda: first(composite_mix()))
    assert isinstance(error, FloatingPointError)


# ── The seed of a leg ────────────────────────────────────────────────────────

def test_a_leg_at_another_position_draws_new_synthetic_rows():
    new, resumed = (first(composite_mix(seed=[SEED, position]))[0]
                    for position in (0, 204))
    assert torch.equal(new[:204], resumed[:204])         # the same real rows
    equal = [torch.equal(a, b) for a, b in zip(new[204:], resumed[204:])]
    assert not any(equal)


def test_the_first_leg_draws_the_rows_of_the_seed_alone():
    """Timestral draws a new run from the seed alone. cf gives the position 0."""
    assert torch.equal(first(composite_mix(seed=[SEED, 0]))[0],
                       first(composite_mix(seed=SEED))[0])


# ── The older paths give the batches of before ───────────────────────────────

@pytest.mark.parametrize("cross, triplets", [(0.0, 0), (0.2, 0), (0.0, 2), (0.2, 2)])
@pytest.mark.parametrize("zero_padding", [False, True])
def test_the_forked_arma_path_does_not_change(cross, triplets, zero_padding):
    loader = create_mixed_forked_arma_dataloader(
        repo_id=None, batch_size=20, C=1, mix_ratio=0.2, T_raw=4096, seed=SEED,
        emit_freq_ids=True, crossfade_ratio=cross, cross_triplets=triplets,
        real_rows=RealRows, zero_padding=zero_padding)
    n_cross = round(20 * cross)
    rng = np.random.default_rng(SEED)
    for batch, real in zip(loader, RealRows(16 - n_cross, True).batches()):
        blocks = [real, generate_forked_arma_batch(4, T_raw=WINDOW, C=1, rng=rng)]
        for make, n in ((generate_crossfade_batch, n_cross),
                        (generate_crossfade_triplets, triplets)):
            blocks.append(make(real, n, rng=rng, zero_padding=zero_padding))
        assert torch.equal(batch[0], torch.cat(blocks))
        assert (batch[1][len(real):] == 0).all() and (batch[1][:len(real)] == 7).all()


@pytest.mark.parametrize("mix, t_raw", [(0.25, WINDOW), (1.0, 2048)])
def test_the_composite_path_with_no_crossfade_does_not_change(mix, t_raw):
    """It keeps the length of --t-raw and the constant slope of the generator."""
    loader = create_mixed_composite_dataloader(
        repo_id=None, batch_size=16, C=1, mix_ratio=mix, T_raw=t_raw, seed=SEED,
        emit_freq_ids=True, real_rows=RealRows)
    n, rng, batches = round(16 * mix), np.random.default_rng(SEED), iter(loader)
    assert not isinstance(loader, PrefetchIterator)
    for _ in range(2):
        x, freq, seas = next(batches)
        want = generate_composite_batch(n, T_raw=t_raw, C=1, rng=rng,
                                        return_labels=True)
        for got, rows in zip((x, freq, seas), want):
            assert torch.equal(got[16 - n:], rows)


def test_a_composite_mix_with_no_synthetic_row_is_the_real_stream():
    loader = create_mixed_composite_dataloader(
        repo_id=None, batch_size=16, C=1, mix_ratio=0.0, real_rows=RealRows)
    assert isinstance(loader, RealRows) and loader.batch_size == 16


# ── The trainer ──────────────────────────────────────────────────────────────

# The terms of dark green at a size the CPU trains in seconds.
TINY = ("--device", "cpu", "--gift-pretrain", "--freq-vocab", "v2",
        "--weight-decay", "0.1", "--t-raw", "4096", "--n-channels", "1",
        "--d-model", "16", "--n-heads", "2", "--num-layers", "1",
        "--num-encoder-layers", "1", "--batch-size", "20",
        "--loss-shape", "cosine_similarity_batch_rep_only",
        "--align-loss-weight", "10.0", "--moco-rep-keys", "--tau-rep", "1.0",
        "--align-target", "teacher", "--ema-embedding", "--ema-encoder",
        "--ema-tau", "0.9", "--tau", "0.10", "--rev-norm-kind", "ewma",
        "--rev-norm-span", "128", "--mixup-p", "0.3", "--freq-emb-dim", "3",
        "--seasonality-emb-dim", "3", "--log-every", "1", "--save-every",
        "1000", "--seed", "20260520", "--no-latent-drift-probe")
MIX = ("--synth-kind", "composite", "--mix-ratio", "0.1",
       "--crossfade-ratio", "0.1", "--crossfade-parents", "all")
SYNTH_SEED = re.compile(r"synthetic seed \[(\d+), (\d+)\]")


def run_trainer(*args):
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    return subprocess.run([sys.executable, str(TRAIN_PY), *args], env=env,
                          capture_output=True, text=True, timeout=900)


@pytest.fixture(scope="module")
def gift(tmp_path_factory):
    """The flags of the corpus of the #419 tests."""
    from tests.test_419_gift_pretrain import build_corpus, write_index
    root = tmp_path_factory.mktemp("corpus_489")
    folder, index, _ = build_corpus(root / "corpus")
    return ("--gift-pretrain-root", str(folder),
            "--gift-pretrain-index", str(write_index(root, index)))


@pytest.fixture(scope="module")
def legs(gift, tmp_path_factory):
    """The output of a run of 3 steps on the mix, and of a leg that resumes
    it to step 5."""
    save = tmp_path_factory.mktemp("legs_489")
    out, resume = [], ()
    for steps in ("3", "5"):
        r = run_trainer(*resume, *TINY, *MIX, *gift, "--total-steps", steps,
                        "--save-dir", str(save), "--run-name", "mix")
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        resume = ("--resume", str(save / "mix_final.pth"))
        out.append(r.stdout)
    return out


def test_the_trainer_trains_on_the_mix(legs):
    assert "hf_bs=16, synth_bs=2, cross_bs=2, total_bs=20" in legs[0]
    assert "[      3]" in legs[0] and "nan" not in legs[0].lower()
    assert "[      5]" in legs[1] and "at step 3" in legs[1]


def test_a_resumed_leg_draws_from_the_seed_and_its_position(legs):
    """The position is the count of the real rows that the run read: 16 rows
    in each of 3 steps."""
    seeds = [SYNTH_SEED.search(out).groups() for out in legs]
    assert seeds == [("20270520", "0"), ("20270520", "48")]


def test_the_trainer_ends_with_an_error_when_the_stream_fails(gift, tmp_path):
    """The corpus loses the file of a source: each read of it fails."""
    flags = dict(zip(gift[::2], gift[1::2]))
    root = tmp_path / "corpus"
    shutil.copytree(flags["--gift-pretrain-root"], root)
    for path in root.glob("era5_*/*.arrow"):
        path.unlink()
    r = run_trainer(*TINY, *MIX, "--gift-pretrain-root", str(root), "--gift-pretrain-index",
                    flags["--gift-pretrain-index"], "--total-steps", "3", "--save-dir",
                    str(tmp_path), "--run-name", "broken")
    assert r.returncode != 0 and "FileNotFoundError" in r.stderr, r.stdout + r.stderr


def test_the_older_paths_keep_their_fixed_seed(gift, tmp_path):
    r = run_trainer(*TINY, "--synth-kind", "forked-arma", "--mix-ratio", "0.1",
                    *gift, "--total-steps", "1", "--save-dir", str(tmp_path),
                    "--run-name", "old")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert not SYNTH_SEED.search(r.stdout)


@pytest.mark.parametrize("flags", [
    ("--synth-kind", "forked-arma", "--mix-ratio", "0.1", "--crossfade-ratio", "0.1"),
    ("--synth-kind", "periodic", "--mix-ratio", "0.1", "--crossfade-ratio", "0.1"),
    ("--synth-kind", "composite", "--mix-ratio", "0.1"),
    ("--synth-kind", "composite", "--mix-ratio", "0.1", "--crossfade-ratio", "0.1",
     "--crossfade-triplets", "1")])
def test_the_trainer_refuses_the_parents_all_out_of_the_mix(flags, tmp_path):
    r = run_trainer(*TINY, *flags, "--crossfade-parents", "all",
                    "--total-steps", "1", "--save-dir", str(tmp_path))
    assert r.returncode != 0 and "--crossfade-parents all needs" in r.stderr


def test_the_crossfade_rows_of_the_composite_rows_need_the_parents_all(tmp_path):
    """The refusal of before."""
    r = run_trainer(*TINY, "--synth-kind", "composite", "--mix-ratio", "0.1",
                    "--crossfade-ratio", "0.1", "--total-steps", "1",
                    "--save-dir", str(tmp_path))
    assert r.returncode != 0 and "require --synth-kind forked-arma" in r.stderr
