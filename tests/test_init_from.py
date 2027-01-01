"""--init-from <save> (#513): a second stage. A new run starts at step 0 from all the weights of a save, the EMA teacher
included, with a new AdamW, the rates from step 0, a new stream and new row counts. A save of another model stops the
run, but the --window and the --forecast-block can change: the run then has those of its command. The run scripts start
the trainer again with the same flags and --resume: the run then continues from its save. The 2 stages are small and run
on the CPU. The first stage has synthetic rows only. The second stage adds rows of the corpus of the tests with
--covariates, as the target run of README.md."""
import csv
import re
import shlex
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402
from test_covariates import corpus  # noqa: E402, F401 (a fixture: 2 target variates and 1 past covariate)

DATA = Path(__file__).resolve().parent / "data"
# A row has 32 values (2 patches, forecast blocks of 1 patch) in the first stage of the fixture first, and 48 values
# (BLOCKS) in the second stage. The checks compare the weights, the latents, the rates, the counts and the records of 2
# runs, and no value of a window. (Before #534: rows of 256 values.)
SMALL = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant --window 32 "
         "--width 32 --heads 2 --encoder-layers 1 --forecaster-layers 1 --batch-size 8 --device cpu").split()
# The window and the forecast blocks of the second stage: 48 values (3 patches) and blocks of 1 to 2 patches, as the
# blocks of 256 values before #534. At 2 patches, each block has 1 patch. A block of 2 patches has a query token in its
# second patch: its anchor is the start of its block (TB.sample_blocks), and with --covariates TB.reading_queries reads
# the keys before this anchor.
BLOCKS = "--window 48 --forecast-block 2".split()
# 1 step on 2 forked ARMA rows, 3 composite rows and 3 crossfade rows. With this rate and this momentum, the student,
# the teacher and the init have different weights. The student takes one AdamW step at the rate 1e-2, and the teacher
# takes 0.1 of it. (Before #534: 3 steps.)
FIRST = SMALL + ("--arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --steps 1 --warmup 1 --lr 1e-2 "
                 "--ema-tau 0.9 --run-name first").split()
# 5 steps on 4 rows of the corpus, 2 forked ARMA rows, 1 composite row and 1 crossfade row. RATES (lr_at, lr 1e-3):
# lr / 3 and 2 lr / 3 in the warmup of 3 steps, lr at its end (step 3), then the linear decay of 2 steps: lr / 2 at
# step 4 and 0 at step 5. A restart after the save of step 1 resumes in the warmup, as before #534 (6 steps and a
# warmup of 4 steps). The decay has 2 steps, as before #534: with 1 step, a decay of another length gives the same
# rates lr and 0.
SECOND = SMALL + BLOCKS + ("--covariates --arma-ratio 0.25 --composite-ratio 0.125 --crossfade-ratio 0.125 --seed 1 "
                           f"--steps 5 --warmup 3 --schedule linear --run-name second --data-root {DATA / 'corpus'} "
                           f"--data-index {DATA / 'index.json.gz'}").split()
REAL, SYNTHETIC = 4, 3       # the rows that a step of SECOND adds to the row counts
RATES = [1e-3 / 3, 2e-3 / 3, 1e-3, 5e-4, 0.0]
# With 4 + 4 layers, the last layer of the encoder, of its teacher and of the forecaster has the variate attention.
DEEP = "--encoder-layers 4 --forecaster-layers 4".split()
SHUFFLE = 64                 # the windows of the shuffle buffer of the stream: the tests need no more


class Stop(Exception):
    """The end of a run before its last step."""


@pytest.fixture(autouse=True)
def small_shuffle_buffer(monkeypatch):
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The last save of the first stage."""
    folder = tmp_path_factory.mktemp("first")
    train.main(FIRST + ["--save-dir", str(folder)])
    return folder / "first_final.pth"


def spy_adamw(patch):
    """With the MonkeyPatch ``patch``: (the rate, the count of the weights that have a state) before each AdamW step."""
    seen, build = [], train.build

    def spy(args, device):
        model, opt = build(args, device)
        opt.register_step_pre_hook(lambda opt, *_: seen.append((opt.param_groups[0]["lr"], len(opt.state))))
        return model, opt
    patch.setattr(train, "build", spy)
    return seen


@pytest.fixture
def adamw(monkeypatch):
    """(the rate, the count of the weights that have a state) before each AdamW step of a test."""
    return spy_adamw(monkeypatch)


def load(path):
    return torch.load(path, weights_only=False)


# ----------------------------------------------------------------------------- the start

# The seed of the random forecast blocks of a pass (forward_pass). With the seed 2, the pass of the rows of
# test_the_first_forward_pass_is_that_of_the_saved_model has a block of 2 patches, thus a query token in the second
# patch of a block: at the seeds 0 and 1, its rows have blocks of 1 patch only (proofs/mut4/blocks_of_the_pass.txt).
PASS_SEED = 2


def forward_pass(model, x, series=None):
    """The latents of a pass on the rows x: h and e of the student, the query tokens, then h of the teacher. ``series``:
    the M.Series of the rows of --covariates. None: each row is a series of its own."""
    ids = torch.zeros(len(x), dtype=torch.long)
    x_norm = model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    xr = model.inputs(x_norm, ids, ids, pad=model.rev_norm.pad_mask)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(PASS_SEED)             # the same random forecast blocks in each pass
        _, h, e = model(xr, pad, series)
        return h, e, train.query_forecasts(model, h, pad, series=series)[0], model.teacher(xr, pad, series)


def first_steps(runs, folder, monkeypatch):
    """(the rows x, their series, forward_pass) at the first step of each run: SECOND and the flags of ``runs``."""
    passes = []

    def first_step(model, x, *args):
        passes.append((x, args[-1], forward_pass(model, x, args[-1])))
        raise Stop
    monkeypatch.setattr(train, "latent_objective", first_step)
    for flags in runs:
        with pytest.raises(Stop):
            train.main(SECOND + flags + ["--save-dir", str(folder)])
    return passes


def test_the_first_forward_pass_is_that_of_the_saved_model(tmp_path, monkeypatch):
    """The first stage has the window and the forecast blocks of SECOND (BLOCKS): the pass of its save draws the blocks
    of the run. (Before #534, the 2 stages had 256 values.)"""
    train.main(FIRST + BLOCKS + ["--save-dir", str(tmp_path / "first")])
    first = tmp_path / "first" / "first_final.pth"
    (x, series, latents), (x_new, *_) = first_steps([["--init-from", str(first)], []], tmp_path, monkeypatch)
    saved = forward_pass(M.load_backbone(first), x, series)
    assert all(torch.equal(a, b) for a, b in zip(latents, saved, strict=True))
    assert not torch.equal(saved[0], saved[3])   # the teacher has its own weights in the save
    # The batch of step 1 is that of a run with no --init-from. NaN marks the values that are not observed.
    torch.testing.assert_close(x, x_new, rtol=0, atol=0, equal_nan=True)


@pytest.mark.group("deep")
def test_the_first_pass_with_covariates_is_that_of_the_saved_model(corpus, tmp_path, monkeypatch):  # noqa: F811
    """The first stage trains on synthetic rows, each a series of its own. In the second stage, the rows of a series
    read each other. At seed 0, the first draw of step 1 gives 2 targets and their past covariate. At the window of 48
    values (BLOCKS, in the 2 stages), the draw has the same series and roles as at 256 values."""
    train.main(FIRST + DEEP + BLOCKS + ["--save-dir", str(tmp_path)])
    save, (index, root) = tmp_path / "first_final.pth", corpus
    (x, series, latents), = first_steps([DEEP + ["--seed", "0", "--data-index", index, "--data-root", root,
                                                 "--init-from", str(save)]], tmp_path, monkeypatch)
    assert series.inverse.tolist() == [0, 0, 0, 1, 2, 3, 4, 5]
    assert series.roles[:3].tolist() == [data.ROLE_TARGET, data.ROLE_TARGET, data.ROLE_PAST_COV]
    model = M.load_backbone(save)
    saved = forward_pass(model, x, series)
    assert all(torch.equal(a, b) for a, b in zip(latents, saved, strict=True))
    # The variate attention is active: another covariate changes the latents of its 2 targets, and of no other series.
    x[2] = -x[2]
    changed = forward_pass(model, x, series)
    for i in (0, 2, 3):      # h of the student, the query tokens, h of the teacher
        assert ((changed[i] - saved[i]).abs().amax(dim=(1, 2, 3)) > 1e-3).tolist() == [True] * 3 + [False] * 5


def rows_of_the_position(batches, cache):
    """data.batches with the rows of each step from the position of the step: the first batch of the stream that starts
    at this position. A resumed run reads new rows from its position (README.md, Saves and resume): with these rows, a
    run and its restarts read the same rows. ``cache`` {(the arguments, the position): the batch} keeps the batch of
    each position. Each step reads a copy of it, thus a stream starts one time for each position."""
    def rows(*args, position, **kwargs):
        while True:
            key = (args, tuple(sorted(kwargs.items())), position)
            if key not in cache:
                cache[key] = next(batches(*args, position=position, **kwargs))
            yield tuple(t.clone() for t in cache[key])
            position += REAL
    return rows


@pytest.fixture(scope="module")
def second(first, tmp_path_factory):
    """(the folder, the file of --init-from, the AdamW steps of spy_adamw, the starts of the stream, the cache of
    rows_of_the_position) of the run of SECOND with no stop, from a copy of the save of the first stage, with a save of
    step 1. Its rows come from rows_of_the_position. A start of the stream is (--seed, the position) of a call of
    data.batches. The test of the start and the test of the restart read this run. Before #534, each test made a run
    with these flags. (The run of the first test had no save of step 1, and it read the rows of one stream.)"""
    folder = tmp_path_factory.mktemp("second")
    init, streams, cache = str(shutil.copy(first, folder / "init_0k.pth")), [], {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        seen, rows = spy_adamw(patch), rows_of_the_position(data.batches, cache)

        def start(*args, **kwargs):
            streams.append((kwargs["seed"], kwargs["position"]))
            return rows(*args, **kwargs)
        patch.setattr(data, "batches", start)
        train.main(SECOND + ["--init-from", init, "--save-at", "1", "--save-dir", str(folder / "whole")])
    return folder, init, seen, streams, cache


@pytest.mark.group("restart")
def test_the_run_starts_at_step_0_with_a_new_adamw_new_rates_and_a_new_stream(second):
    folder, _, adamw, streams, _ = second
    assert streams == [(1, 0)]                   # --seed, and no row read before
    assert adamw[0][1] == 0 and [lr for lr, _ in adamw] == pytest.approx(RATES)
    log = csv.DictReader((folder / "whole" / "second_losses.csv").read_text().splitlines())
    assert [[int(r[k]) for k in ("step", "hf_rows_consumed", "synth_rows_consumed")] for r in log] == [
        [step, REAL * step, SYNTHETIC * step] for step in range(1, 6)]
    state = load(folder / "whole" / "second_final_optimizer.pth")
    assert {int(s["step"]) for s in state["optimizer_state_dict"]["state"].values()} == {state["step"]} == {5}


# ----------------------------------------------------------------------------- the stop and the resume

@pytest.mark.group("restart")
def test_a_restart_gives_the_rates_and_the_weights_of_a_run_with_no_stop(first, second, adamw, tmp_path,
                                                                           monkeypatch):
    """The stop is after the save of step 1, in the warmup. The first restart is that of the run scripts: the same flags
    and --resume <save>. The second restart has no --init-from. The file of --init-from does not exist at a restart:
    the run reads the weights of its save only. Each save of the run records this file, also after a restart. The run
    with no stop is the fixture ``second``.

    A resumed run reads new rows from its position (README.md, Saves and resume). Here the rows of each step come from
    the position of the step, thus all the runs read the same rows."""
    folder, init, whole, _, cache = second
    save = train.save

    def save_and_stop(*args):
        save(*args)
        raise Stop
    monkeypatch.setattr(data, "batches", rows_of_the_position(data.batches, cache))
    flags, parts = SECOND + ["--init-from", init, "--save-at", "1"], tmp_path / "parts"
    assert [lr for lr, _ in whole] == pytest.approx(RATES)
    with monkeypatch.context() as patch, pytest.raises(Stop):
        patch.setattr(train, "save", save_and_stop)
        train.main(flags + ["--save-dir", str(parts)])
    assert len(adamw) == 1
    Path(init).unlink()
    for restart, name in ((flags, "second_r2"), (SECOND, "second_r3")):
        del adamw[1:]
        train.main(restart + ["--save-dir", str(parts), "--resume", str(parts / "second_0k.pth")])
        assert adamw == whole
        ends = [folder / "whole" / "second_final", parts / f"{name}_final"]
        a, b = (load(f"{end}.pth") for end in ends)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        a, b = (load(f"{end}_optimizer.pth")["optimizer_state_dict"]["state"] for end in ends)
        assert a.keys() == b.keys() and all(torch.equal(a[i][k], b[i][k]) for i in a for k in a[i])
    for end in (folder / "whole" / "second_0k", folder / "whole" / "second_final", parts / "second_0k",
                parts / "second_r2_final", parts / "second_r3_final"):
        assert load(f"{end}_optimizer.pth")["init_from"] == init
    assert load(first.with_name("first_final_optimizer.pth"))["init_from"] is None


# ----------------------------------------------------------------------------- another window

def test_a_save_of_another_window_starts_a_run_at_the_window_of_the_command(first, tmp_path, monkeypatch):
    """A save of window 32 (2 patches, forecast blocks of 1) starts a run of window 256 on synthetic rows. The first
    step has all the weights of the save, the teacher included. The model of the run, its saves and the save of its
    restart have the window and the default forecast block of the command: 16 and 2 patches. (Before #534: a save of
    window 1,024 (64 patches, blocks of 8) and a run of window 4,096 (256 patches, blocks of 32).)"""
    starts, objective = [], train.latent_objective

    def first_weights(model, *args):
        if not starts:
            starts.append({k: v.clone() for k, v in model.state_dict().items()})
        return objective(model, *args)
    monkeypatch.setattr(train, "latent_objective", first_weights)
    flags = FIRST + ["--window", "256", "--steps", "2", "--save-at", "1", "--run-name", "second", "--init-from",
                     str(first), "--save-dir", str(tmp_path)]
    train.main(flags)
    train.main(flags + ["--resume", str(tmp_path / "second_0k.pth")])     # the restart of the run scripts
    saved, (start,) = load(first), starts
    assert start.keys() == saved.keys() and any(k.startswith("teacher_") for k in saved)
    assert all(torch.equal(start[k], saved[k]) for k in saved if k != "arch_config")
    window = lambda state: (M.config_of(state)["window"], M.config_of(state)["block_size"])
    assert window(saved) == (2, 1)
    for state in (start, *(load(tmp_path / f"second_{end}.pth") for end in ("0k", "final", "r2_final"))):
        assert window(state) == (16, 2)
    assert M.load_backbone(tmp_path / "second_r2_final.pth").window == 16
    assert load(tmp_path / "second_r2_final_optimizer.pth")["init_from"] == str(first)


# ----------------------------------------------------------------------------- the errors

def error_of(flags, folder, monkeypatch):
    """The error of a run that stops before the stream starts and before the run writes a file."""
    def stream(*args, **kwargs):
        raise AssertionError("the stream starts")
    monkeypatch.setattr(data, "batches", stream)
    with pytest.raises((SystemExit, RuntimeError)) as stop:
        train.main(flags + ["--save-dir", str(folder)])
    assert not list(folder.iterdir())
    return str(stop.value)


def error_of_init(save, flags, folder, monkeypatch):
    return error_of(SECOND + flags.split() + ["--init-from", str(save)], folder, monkeypatch)


@pytest.mark.parametrize("record, save_has", [
    ({"init_from": "a_80k.pth"}, "a_80k.pth"),      # a run from another file
    ({"init_from": None}, "(no record)"),           # a run with no --init-from
    ({}, "(no record)")])                           # a save of the code before --init-from
def test_a_resume_of_a_save_with_another_init_from_stops(record, save_has, first, tmp_path, monkeypatch):
    save, folder = tmp_path / "s_0k.pth", tmp_path / "run"
    folder.mkdir()
    state = load(first.with_name("first_final_optimizer.pth"))
    del state["init_from"]
    torch.save({**state, **record}, tmp_path / "s_0k_optimizer.pth")
    error = error_of(FIRST + ["--init-from", "b_80k.pth", "--resume", str(save)], folder, monkeypatch)
    assert f"--resume {save}: the save has --init-from {save_has}, and the command has --init-from b_80k.pth." in error


@pytest.mark.parametrize("flags, save_has, command_has", [
    ("--width 64", "--width 32", "--width 64"),
    ("--width 64 --window 512", "--width 32", "--width 64"),     # another window is no error
    ("--encoder-layers 2 --conv-kernel 0", "--encoder-layers 1 --conv-kernel 3", "--encoder-layers 2 --conv-kernel 0"),
    ("--time-scale-embedding learned", "--time-scale-embedding zero", "--time-scale-embedding learned"),
    # The next flags change no shape of a weight.
    ("--heads 4", "--heads 2", "--heads 4"),
    ("--dropkey 0.7", "--dropkey 0.0", "--dropkey 0.7"),
    ("--mup true", "--mup false", "--mup true")])
def test_a_save_of_other_model_flags_stops(flags, save_has, command_has, first, tmp_path, monkeypatch):
    error = error_of_init(first, flags, tmp_path, monkeypatch)
    assert f"--init-from {first}: the save has {save_has}, and the command has {command_has}." in error


@pytest.fixture(scope="module")
def first_mup(tmp_path_factory):
    """The last save of the first stage with muP (train.MUP)."""
    folder = tmp_path_factory.mktemp("first_mup")
    train.main(FIRST + ["--mup", "true", "--save-dir", str(folder)])
    return folder / "first_final.pth"


@pytest.mark.group("deep")
@pytest.mark.parametrize("record", [True, False])
def test_a_run_from_a_save_of_mup_has_the_mup_arguments_of_its_command(record, first_mup, tmp_path, monkeypatch):
    """--init-from a save of muP with another --mup-init-input: the run has the muP arguments of its command, as it
    has the arch_config of its command. A save with no muP arguments (``record`` False: a save of the code before
    them) starts the run as before."""
    save = first_mup
    if not record:
        state, save = load(first_mup), tmp_path / "old.pth"
        del state[M.MUP_RECORD]
        torch.save(state, save)
    models = []

    def first_step(model, *args):
        models.append(model)
        raise Stop
    monkeypatch.setattr(train, "latent_objective", first_step)
    with pytest.raises(Stop):
        train.main(SECOND + ["--mup", "true", "--mup-init-input", "1", "--init-from", str(save), "--save-dir",
                             str(tmp_path / "run")])
    assert M.mup_of(load(first_mup)) == dict(train.MUP, rule=M.MUP_RULE)
    assert M.mup_of(models[0].state_dict()) == dict(train.MUP, init_input=1.0, rule=M.MUP_RULE)


def test_a_save_of_our_backbone_stops_the_timestral_backbone(tmp_path, monkeypatch):
    save, folder = tmp_path / "ours.pth", tmp_path / "run"
    folder.mkdir()
    torch.save(M.build_backbone(width=32, heads=2, encoder_layers=1, forecaster_layers=1).state_dict(), save)
    error = error_of_init(save, "", folder, monkeypatch)
    assert "the save has --arch ours " in error and "the command has --arch timestral " in error


def test_a_save_with_no_teacher_stops(first, tmp_path, monkeypatch):
    save, folder = tmp_path / "student.pth", tmp_path / "run"
    folder.mkdir()
    torch.save({k: v for k, v in load(first).items() if not k.startswith("teacher_")}, save)
    assert re.search(r"Missing key\(s\).*teacher_", error_of_init(save, "", folder, monkeypatch))


# ----------------------------------------------------------------------------- the target run

def test_the_command_of_the_target_run():
    """The command of README.md: its flags, the rows of a step at the shares of arm 3 of timestral-reproduction#25, and
    the largest draw of the index, which must fit in the GiftEvalPretrain rows of a step."""
    blocks = "\n".join(re.findall(r"```bash\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S))
    command, = [line for line in blocks.replace("\\\n", " ").splitlines() if "--init-from" in line]
    args = train.parse_args(shlex.split(command)[2:])
    assert (args.window, args.covariates, args.seed, args.steps) == (8192, True, 1, 80000)
    assert (args.schedule, args.lr, args.warmup, args.mixup_p) == ("linear", 1e-3, 10000, 0.3)
    shares = dict(mix=args.mix, triplets=args.triplets, arma_ratio=args.arma_ratio,
                  composite_ratio=args.composite_ratio, crossfade_ratio=args.crossfade_ratio)
    assert data.step_rows(66, **shares) == {"real": 53, "arma": 2, "composite": 5, "cross": 6, "triplet": 0}
    rows = data.step_rows(args.batch_size, **shares)
    assert rows == {"real": 206, "arma": 8, "composite": 19, "cross": 23, "triplet": 0}
    assert data.largest_draw(data.families(data.load_index())) == 53 <= rows["real"]


def test_the_rows_of_a_step_at_window_32768_and_batch_64():
    """The second phase of cf#513 (window 32,768, batch 64) has the rows of a step of the Timestral run
    moirai_cov8h_d2z_32k. Its forecast blocks have 1 to 256 patches, 1/8 of the window."""
    args = train.parse_args(("--arch timestral --query-tokens --covariates --window 32768 --batch-size 64 "
                             "--arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125").split())
    rows = data.step_rows(args.batch_size, args.mix, args.arma_ratio, args.composite_ratio, args.crossfade_ratio,
                          args.triplets)
    assert rows == {"real": 53, "arma": 2, "composite": 4, "cross": 5, "triplet": 0}
    assert args.forecast_block == 256
