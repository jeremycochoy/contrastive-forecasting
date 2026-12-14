"""The schedules of the rate (#513). constant and cosine keep the rates of before. With linear (D2Z, arXiv 2502.15938),
the rate decreases on a straight line from --lr at the end of the warmup to 0 at the last step. Each save records
--schedule and --steps, and a --resume that changes a linear decay stops. The trainings run on the CPU: a small model on
synthetic rows only, thus no test reads the Hub."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402

# The target run of README.md, with the default --lr 1e-3 and --warmup 10000.
TARGET = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant "
          "--window 8192 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 0 "
          "--steps 80000 --schedule linear --run-name timestral_w8192_align_rep1c_synth_d2z80k").split()
# The rates of the code before linear (2aca8aa7), with the defaults --steps 166000, --lr 1e-3 and --warmup 10000.
OLD_RATES = {
    "constant": {1: 1e-07, 5000: 0.0005, 10000: 0.001, 10001: 0.001, 88000: 0.001, 166000: 0.001},
    "cosine": {1: 1e-07, 5000: 0.0005, 10000: 0.001, 10001: 0.000999999999898611, 49000: 0.0008535533905932737,
               88000: 0.0005, 166000: 0.0}}
# 6 steps with a warmup of 2 steps. A step has 2 forked ARMA rows, 3 composite rows and 3 crossfade rows of 256 values.
SMALL = ("--arch timestral --query-tokens --window 256 --width 32 --heads 2 --encoder-layers 1 --forecaster-layers 1 "
         "--batch-size 8 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --steps 6 --warmup 2 "
         "--device cpu --run-name t").split()
# The rates of the steps 4 to 6 of SMALL with cosine: the middle of the decay, 3/4 of it, and its end.
COSINE_4_TO_6 = [5e-4, 1.4644660940672628e-4, 0.0]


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


@pytest.fixture(scope="module")
def save_of(tmp_path_factory):
    """save_of(schedule): the save of step 3 of a run of SMALL. Each schedule trains one time. "old" is a save of the
    code before linear: a save of constant with no record of its flags."""
    folder = tmp_path_factory.mktemp("saves")

    def path(schedule):
        save, state_file = folder / f"{schedule}_0k.pth", folder / f"{schedule}_0k_optimizer.pth"
        if not save.exists():
            train.main(SMALL + ["--schedule", "constant" if schedule == "old" else schedule, "--save-at", "3",
                                "--run-name", schedule, "--save-dir", str(folder)])
            if schedule == "old":
                state = torch.load(state_file, weights_only=False)
                torch.save({k: v for k, v in state.items() if k not in ("schedule", "steps")}, state_file)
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

class Stop(Exception):
    """The runner stops the trainer after a save."""


def test_each_resume_continues_the_linear_decay(rates, tmp_path, monkeypatch):
    """The stop loop of the runner: the trainer stops after its save of step 2 (the end of the warmup), then after its
    save of step 4, and each start resumes from the last save."""
    flags = SMALL + ["--schedule", "linear", "--save-every", "2", "--save-dir"]
    train.main(flags + [str(tmp_path / "whole")])
    whole = rates[:]
    assert whole == pytest.approx([5e-4, 1e-3, 7.5e-4, 5e-4, 2.5e-4, 0.0]) and whole[-1] == 0
    parts, save = tmp_path / "parts", train.save

    def save_and_stop(*args):
        save(*args)
        raise Stop
    rates.clear()
    with monkeypatch.context() as patch:
        patch.setattr(train, "save", save_and_stop)
        for resume, steps in (([], 2), (["--resume", str(parts / "t_0k.pth")], 4)):
            with pytest.raises(Stop):
                train.main(flags + [str(parts)] + resume)
            assert len(rates) == steps
    train.main(flags + [str(parts), "--resume", str(parts / "t_r2_0k.pth")])
    assert rates == whole
    for name, step in (("t_0k", 2), ("t_r2_0k", 4), ("t_r3_final", 6)):
        state = torch.load(parts / f"{name}_optimizer.pth", weights_only=False)
        assert (state["step"], state["schedule"], state["steps"]) == (step, "linear", 6)


def error_of_resume(save, flags, folder):
    """The error of a --resume that stops before it writes a file."""
    with pytest.raises(SystemExit) as stop:
        train.main(SMALL + flags.split() + ["--resume", str(save), "--save-dir", str(folder)])
    assert not list(folder.iterdir())
    return str(stop.value)


@pytest.mark.parametrize("saved, flags", [
    ("linear", "--schedule linear --steps 8"), ("linear", "--schedule constant --steps 6"),
    ("linear", "--schedule cosine --steps 6"), ("constant", "--schedule linear --steps 6"),
    ("cosine", "--schedule linear --steps 6")])
def test_a_resume_that_changes_a_linear_decay_stops(saved, flags, save_of, tmp_path):
    assert f"the save has --schedule {saved} --steps 6, and the command has {flags}." in error_of_resume(
        save_of(saved), flags, tmp_path)


def test_linear_does_not_resume_a_save_with_no_record(save_of, tmp_path):
    assert "the save has no record of --schedule." in error_of_resume(save_of("old"), "--schedule linear", tmp_path)


@pytest.mark.parametrize("saved, flags, expected", [
    ("old", "--schedule constant", [1e-3] * 3), ("old", "--schedule cosine", COSINE_4_TO_6),
    ("constant", "--schedule constant --steps 8", [1e-3] * 5), ("constant", "--schedule cosine", COSINE_4_TO_6)])
def test_a_resume_with_no_linear_decay_stays_as_before(saved, flags, expected, save_of, rates, tmp_path):
    save = save_of(saved)
    rates.clear()           # the rates of the run that made the save
    train.main(SMALL + flags.split() + ["--resume", str(save), "--save-dir", str(tmp_path)])
    assert rates == pytest.approx(expected)
