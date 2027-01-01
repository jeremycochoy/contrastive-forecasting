"""The schedules of the rate (#513). constant and cosine keep the rates of before. With linear (D2Z, arXiv 2502.15938),
the rate decreases on a straight line from --lr at the end of the warmup to 0 at the last step. Each save records
--schedule, --steps, --lr and --warmup, and a --resume that changes a linear decay stops. The trainings run on the CPU:
a small model on synthetic rows only, thus no test reads the Hub. The last tests check --schedule of train_head.py: a
head with no flag keeps the rate of each step of before, a head run reads the corpus of the tests, and a head --resume
that changes --schedule or --steps stops."""
import contextlib
import io
import math
import shutil
import sys
from pathlib import Path

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

# The target run of README.md, with the default --lr 1e-3 and --warmup 10000.
TARGET = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant "
          "--window 8192 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 0 "
          "--steps 80000 --schedule linear --run-name timestral_w8192_align_rep1c_synth_d2z80k").split()
# The rates of the code before linear (2aca8aa7), with the defaults --steps 166000, --lr 1e-3 and --warmup 10000.
OLD_RATES = {
    "constant": {1: 1e-07, 5000: 0.0005, 10000: 0.001, 10001: 0.001, 88000: 0.001, 166000: 0.001},
    "cosine": {1: 1e-07, 5000: 0.0005, 10000: 0.001, 10001: 0.000999999999898611, 49000: 0.0008535533905932737,
               88000: 0.0005, 166000: 0.0}}
# 6 steps with a warmup of 2 steps. A step has 2 forked ARMA rows, 3 composite rows and 3 crossfade rows of 32 values
# (2 patches). The tests read the rates and the records of the saves, and no value of a row. Thus a window of 32
# values (256 before #534) changes no check, and a step costs less.
SMALL = ("--arch timestral --query-tokens --window 32 --width 32 --heads 2 --encoder-layers 1 --forecaster-layers 1 "
         "--batch-size 8 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --steps 6 --warmup 2 "
         "--device cpu --run-name t").split()
# SMALL with no EMA teacher, no L_rep, no SIGReg and no mixup: the runs whose checks read only the rates and the
# records of the saves. These flags change no rate and no record of a save, and a step costs less. The run of cosine
# (save_of) has the loss and the teacher of SMALL: the heads read its backbone.
LEAN = SMALL + "--teacher none --rep-weight 0 --sigreg-e 0 --sigreg-h 0 --mixup-p 0".split()
# The stop loop of test_each_resume_continues_the_linear_schedule: 7 steps of LEAN with linear, a warmup of 3 steps and
# a save of each step. The trainer stops after its saves of the steps of STOPS. LINEAR: the rates of the 7 steps
# (lr_at). In the warmup, the rate is lr * step / 3. The rate is lr at the end of the warmup, then it decreases on a
# straight line to 0 at step 7. The decay has 4 steps: a cosine gives 8.54e-4 and 1.46e-4 in place of 7.5e-4 and
# 2.5e-4. (With a decay of 2 steps, the cosine and the straight line give the same rates.)
LOOP = ["--schedule", "linear", "--steps", "7", "--warmup", "3", "--save-every", "1"]
STOPS = (1, 3, 4)
LINEAR = [1e-3 / 3, 2e-3 / 3, 1e-3, 7.5e-4, 5e-4, 2.5e-4, 0.0]
# The rates of the steps 4 to 6 of SMALL with cosine: the middle of the decay, 3/4 of it, and its end.
COSINE_4_TO_6 = [5e-4, 1.4644660940672628e-4, 0.0]


class Stop(Exception):
    """The runner stops the trainer after a save."""


def stop_after_the_saves(patch, steps):
    """With the MonkeyPatch ``patch``: the trainer stops after its saves of the steps ``steps``."""
    save = train.save

    def save_and_stop(path, model, opt, step, *args):
        save(path, model, opt, step, *args)
        if step in steps:
            raise Stop
    patch.setattr(train, "save", save_and_stop)


@pytest.fixture
def rates(monkeypatch):
    """The rate of each AdamW step of the trainings of a test."""
    seen, build = [], train.build

    def spy(args, device):
        model, opt = build(args, device)
        opt.register_step_pre_hook(lambda opt, *_: seen.extend(g["lr"] for g in opt.param_groups))
        return model, opt
    monkeypatch.setattr(train, "build", spy)
    return seen


# The run and the step of the save of each schedule of save_of.
SAVES = {"constant": (LEAN, 3), "linear": (LEAN, 1), "cosine": (SMALL, 3)}


@pytest.fixture(scope="module")
def save_of(tmp_path_factory):
    """save_of(schedule): a save of a run of SMALL or LEAN (SAVES). Each of constant, linear and cosine trains one
    time, and its run stops after this save: the next steps change no file of the save. constant: the save of step 3
    of LEAN, which the resumes read. cosine: the save of step 3 of SMALL, the backbone of the heads. linear: the save
    of step 1 of LEAN. The errors read only the records of the saves. "old" is a save of the code before linear: a
    save of constant with no record of its flags. "5b42648b" is a save of the first code with linear: it has no record
    of --lr and --warmup. Each of the 2 is a copy of the save of its schedule with these records removed. (Before #534:
    5 runs of SMALL of 6 steps, one for each save, and the save of step 3. The heads read the save of constant. old and
    5b42648b trained the run of their schedule again.)"""
    old = {"old": ("constant", ("schedule", "steps", "lr", "warmup")), "5b42648b": ("linear", ("lr", "warmup"))}
    folder = tmp_path_factory.mktemp("saves")

    def path(schedule):
        save, state_file = folder / f"{schedule}_0k.pth", folder / f"{schedule}_0k_optimizer.pth"
        if not save.exists():
            flag, no_record = old.get(schedule, (schedule, ()))
            if no_record:
                source = path(flag)
                shutil.copy(source, save)
                state = torch.load(source.with_name(f"{flag}_0k_optimizer.pth"), weights_only=False)
                torch.save({k: v for k, v in state.items() if k not in no_record}, state_file)
            else:
                run, step = SAVES[flag]
                with pytest.MonkeyPatch.context() as patch, pytest.raises(Stop):
                    stop_after_the_saves(patch, {step})
                    train.main(run + ["--schedule", flag, "--save-at", str(step), "--run-name", schedule,
                                      "--save-dir", str(folder)])
        return save
    return path


# ----------------------------------------------------------------------------- the rates

@pytest.mark.parametrize("schedule", OLD_RATES)
def test_constant_and_cosine_keep_the_rates_of_before(schedule):
    args = train.parse_args(["--schedule", schedule])
    assert {step: train.lr_at(step, args) for step in OLD_RATES[schedule]} == OLD_RATES[schedule]


def test_the_default_schedule_of_each_loss_does_not_change():
    assert [train.parse_args(["--loss", loss]).schedule for loss in ("align", "contrastive", "values")] == [
        "constant", "constant", "cosine"]


def test_the_rates_of_the_target_run():
    args = train.parse_args(TARGET)
    assert (args.lr, args.warmup, args.steps, args.schedule) == (1e-3, 10000, 80000, "linear")
    # The middle and the end of the warmup, the middle of the decay, 3/4 of it (a cosine gives 1.46e-4), the last step.
    expected = {5000: 5e-4, 10000: 1e-3, 45000: 5e-4, 62500: 2.5e-4, 80000: 0.0}
    assert {step: train.lr_at(step, args) for step in expected} == expected


@pytest.mark.parametrize("steps", ["10000", "5000"])
def test_linear_needs_a_warmup_that_ends_before_the_last_step(steps, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--schedule", "linear", "--steps", steps])     # the default warmup: 10,000 steps
    assert "--schedule linear needs --warmup less than --steps" in capsys.readouterr().err


# ----------------------------------------------------------------------------- the resume

def test_each_resume_continues_the_linear_schedule(rates, tmp_path, monkeypatch):
    """The stop loop of the runner: the trainer stops after its saves of the steps 1, 3 and 4, and each start resumes
    from the last save. The first stop and its resume are in the warmup. The second stop is at the end of the warmup,
    and its resume starts the decay. The third stop and its resume are in the decay. (Before #534: 2 runs of 6 steps,
    with the warmups 2 and 4 and the stops after the saves of the steps 2 and 4. The one loop of 7 steps has the stops
    of the 2 runs: in the warmup, at its end, and in the decay.)"""
    flags = LEAN + LOOP + ["--save-dir"]
    train.main(flags + [str(tmp_path / "whole")])
    whole = rates[:]
    assert whole == pytest.approx(LINEAR) and whole[-1] == 0
    parts, resume = tmp_path / "parts", []
    rates.clear()
    with monkeypatch.context() as patch:
        stop_after_the_saves(patch, STOPS)
        for steps, name in zip(STOPS, ("t", "t_r2", "t_r3")):
            with pytest.raises(Stop):
                train.main(flags + [str(parts)] + resume)
            assert len(rates) == steps
            resume = ["--resume", str(parts / f"{name}_0k.pth")]
    train.main(flags + [str(parts)] + resume)
    assert rates == whole
    for name, step in (("t_0k", 1), ("t_r2_0k", 3), ("t_r3_0k", 4), ("t_r4_final", 7)):
        state = torch.load(parts / f"{name}_optimizer.pth", weights_only=False)
        assert [state[k] for k in ("step", "schedule", "steps", "lr", "warmup")] == [step, "linear", 7, 1e-3, 3]


def error_of_resume(save, flags, folder):
    """The error of a --resume that stops before it writes a file. The command has the flags of SMALL. The run stops
    before it reads the weights of the save, thus a save of LEAN gives the same error."""
    with pytest.raises(SystemExit) as stop:
        train.main(SMALL + flags.split() + ["--resume", str(save), "--save-dir", str(folder)])
    assert not list(folder.iterdir())
    return str(stop.value)


@pytest.mark.group("saves")
@pytest.mark.parametrize("saved, flags, save_has, command_has", [
    ("linear", "--schedule linear --steps 8", "--steps 6", "--steps 8"),
    ("linear", "--schedule linear --lr 5e-4", "--lr 0.001", "--lr 0.0005"),
    ("linear", "--schedule linear --warmup 1", "--warmup 2", "--warmup 1"),
    ("linear", "--schedule constant", "--schedule linear", "--schedule constant"),
    ("linear", "--schedule cosine", "--schedule linear", "--schedule cosine"),
    ("constant", "--schedule linear", "--schedule constant", "--schedule linear"),
    ("cosine", "--schedule linear --lr 5e-4", "--schedule cosine --lr 0.001", "--schedule linear --lr 0.0005"),
    ("5b42648b", "--schedule linear", "--lr (no record) --warmup (no record)", "--lr 0.001 --warmup 2")])
def test_a_resume_that_changes_a_linear_decay_stops(saved, flags, save_has, command_has, save_of, tmp_path):
    assert f"the save has {save_has}, and the command has {command_has}." in error_of_resume(
        save_of(saved), flags, tmp_path)


@pytest.mark.group("saves")
def test_linear_does_not_resume_a_save_with_no_record(save_of, tmp_path):
    assert "the save has no record of --schedule." in error_of_resume(save_of("old"), "--schedule linear", tmp_path)


@pytest.mark.group("resumes")
@pytest.mark.parametrize("saved, flags, expected", [
    ("old", "--schedule constant", [1e-3] * 3), ("old", "--schedule cosine", COSINE_4_TO_6),
    ("constant", "--schedule constant --steps 8", [1e-3] * 5), ("constant", "--schedule cosine", COSINE_4_TO_6),
    ("constant", "--schedule constant --lr 5e-4 --warmup 1", [5e-4] * 3)])
def test_a_resume_with_no_linear_decay_stays_as_before(saved, flags, expected, save_of, rates, tmp_path):
    """The resumed run has the flags of LEAN, as the run of its save."""
    save = save_of(saved)
    rates.clear()           # the rates of the run that made the save
    train.main(LEAN + flags.split() + ["--resume", str(save), "--save-dir", str(tmp_path)])
    assert rates == pytest.approx(expected)


# ----------------------------------------------------------------------------- the heads (train_head.py)

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# The rate, the warmup and the schedule of each head before --schedule (a95a40ef).
HEADS_BEFORE = {"attention": dict(lr=1e-3, warmup=0, schedule="constant"),
                "resblock": dict(lr=5e-4, warmup=1000, schedule="cosine"),
                "linear": dict(lr=1e-3, warmup=0, schedule="constant")}
# A head run reads the windows of the corpus through a shuffle buffer of 64 windows (4,096 before #534). The checks
# read the rates and the records of the saves, and no value of a window.
SHUFFLE = 64


def head_scale_before(step, recipe, steps):
    """lr_scale of train_head.py before --schedule (a95a40ef): a share of the rate of the recipe."""
    if step < recipe["warmup"]:
        return step / recipe["warmup"]
    if recipe["schedule"] == "constant":
        return 1.0
    if step >= steps:
        return 0.1
    t = (step - recipe["warmup"]) / max(steps - recipe["warmup"], 1)
    return 0.1 + 0.5 * (1.0 - 0.1) * (1.0 + math.cos(math.pi * t))


def head_args(*flags):
    return train_head.parse_args(["--backbone", "X.pth", *flags])


@pytest.mark.parametrize("head", HEADS_BEFORE)
@pytest.mark.parametrize("steps", [[], ["--steps", "15000"]])
def test_a_head_with_no_schedule_flag_keeps_the_rate_of_each_step(head, steps):
    args = head_args("--head", head, *steps)
    recipe, before = train_head.head_recipe(args), HEADS_BEFORE[head]
    assert (args.schedule, recipe["lr"], recipe["warmup"]) == (before["schedule"], before["lr"], before["warmup"])
    each_step = range(args.steps + 2)
    assert [train_head.lr_scale(s, recipe, args.steps) for s in each_step] == [
        head_scale_before(s, before, args.steps) for s in each_step]


@pytest.mark.parametrize("head", HEADS_BEFORE)
def test_the_linear_decay_of_a_head(head):
    args = head_args("--head", head, "--steps", "15000", "--schedule", "linear")
    recipe, w = train_head.head_recipe(args), HEADS_BEFORE[head]["warmup"]
    # The end of the warmup, the middle of the decay, 3/4 of it (the cosine of the head gives 0.23), the last step.
    expected = {w: 1.0, (w + 15000) // 2: 0.5, (w + 3 * 15000) // 4: 0.25, 15000: 0.0, 15001: 0.0}
    assert {s: train_head.lr_scale(s, recipe, args.steps) for s in expected} == expected
    assert train_head.lr_scale(w // 2, recipe, args.steps) == (0.5 if w else 1.0)    # the warmup does not change


def test_a_linear_head_needs_more_steps_than_its_warmup(capsys):
    with pytest.raises(SystemExit):
        head_args("--schedule", "linear", "--steps", "1000")
    assert "--schedule linear needs --steps more than the warmup of --head resblock (1000 steps)" in (
        capsys.readouterr().err)


# The flags of the short head runs: the linear head reads the corpus of the tests.
HEAD_RUN = ["--head", "linear", "--batch-size", "4", "--device", "cpu", "--run-name", "h"] + CORPUS


def head_rates(backbone, flags, folder, resume=None):
    """The rate of each AdamW step of a head run of train_head.main."""
    seen = []
    hook = register_optimizer_step_pre_hook(lambda opt, *_: seen.extend(g["lr"] for g in opt.param_groups))
    try:
        train_head.main(["--backbone", backbone, *flags.split(), "--save-dir", str(folder)] + HEAD_RUN
                        + (["--resume", str(resume)] if resume else []))
    finally:
        hook.remove()
    return seen


@pytest.fixture(scope="module")
def head_run(save_of, tmp_path_factory):
    """A run of 4 steps of the linear head with linear, with a save of step 3. Its backbone is the save of cosine of
    SMALL. It gives (the backbone, the folder, the rate of each AdamW step, the output). The test of the records and
    head_save read this run. Before #534, each made a run with these flags."""
    folder, backbone, out = tmp_path_factory.mktemp("head"), str(save_of("cosine")), io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(out):
        patch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        seen = head_rates(backbone, "--schedule linear --steps 4 --save-every 3", folder)
    return backbone, folder, seen, out.getvalue()


@pytest.mark.group("saves")
def test_a_head_run_records_its_schedule(head_run):
    """4 steps of the linear head with linear on the backbone of SMALL: the rate of each AdamW step, the log header
    line, and the record of each save."""
    _, folder, seen, out = head_run
    assert seen == pytest.approx([1e-3, 7.5e-4, 5e-4, 2.5e-4])
    assert "4 steps of 4 windows of 32 values, schedule linear" in out
    for name, step in (("h_0k", 3), ("h_final", 4)):
        state = torch.load(folder / f"{name}_optimizer.pth", weights_only=False)
        assert [state[k] for k in ("step", "schedule", "steps")] == [step, "linear", 4]


@pytest.fixture(scope="module")
def head_save(head_run):
    """(the backbone, the save of step 3 of a head run of 4 steps with linear, the same save with no record of
    --schedule and --steps: a save of the code before --schedule)."""
    backbone, folder, *_ = head_run
    shutil.copy(folder / "h_0k.pth", folder / "old_0k.pth")
    state = torch.load(folder / "h_0k_optimizer.pth", weights_only=False)
    torch.save({k: v for k, v in state.items() if k not in ("schedule", "steps")}, folder / "old_0k_optimizer.pth")
    return backbone, folder / "h_0k.pth", folder / "old_0k.pth"


@pytest.fixture
def small_shuffle_buffer(monkeypatch):
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)


@pytest.mark.group("saves")
@pytest.mark.parametrize("flags, save_has, command_has", [
    ("--schedule cosine --steps 4", "--schedule linear", "--schedule cosine"),
    ("--schedule linear --steps 8", "--steps 4", "--steps 8"),
    ("--schedule constant --steps 6", "--schedule linear --steps 4", "--schedule constant --steps 6")])
def test_a_head_resume_that_changes_its_rates_stops(flags, save_has, command_has, head_save, tmp_path):
    backbone, save, _ = head_save
    with pytest.raises(SystemExit) as stop:
        head_rates(backbone, flags, tmp_path, save)
    assert f"the save has {save_has}, and the command has {command_has}." in str(stop.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.group("saves")
def test_a_head_resume_with_the_flags_of_its_save_continues_its_rates(head_save, small_shuffle_buffer, tmp_path):
    backbone, save, _ = head_save
    assert head_rates(backbone, "--schedule linear --steps 4", tmp_path, save) == pytest.approx([2.5e-4])
    state = torch.load(tmp_path / "h_final_optimizer.pth", weights_only=False)
    assert [state[k] for k in ("step", "schedule", "steps")] == [4, "linear", 4]


@pytest.mark.group("saves")
def test_a_head_save_with_no_record_resumes_as_before(head_save, small_shuffle_buffer, tmp_path):
    """The cosine of the linear head (no warmup) over 6 steps, at the steps 3 to 5 (from 0)."""
    backbone, _, old = head_save
    assert head_rates(backbone, "--schedule cosine --steps 6", tmp_path, old) == pytest.approx(
        [5.5e-4, 3.25e-4, 1.6029e-4], rel=1e-4)
