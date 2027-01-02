"""The momentum of the EMA teacher (#513): the default linear ramp from --ema-tau to 1 over the run, and
--ema-schedule constant, which keeps --ema-tau at each step. The training steps run on the CPU with a small model."""
import csv
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# The loss of the runs of #513 on the smallest model that runs the same code (#534): width 8, 1 head, 1 layer in each
# stack, 4 patches with forecast blocks of 1 to 2 patches. 3 steps: a teacher that stops after 2 updates fails.
TINY = ["--arch", "timestral", "--query-tokens", "--loss", "contrastive", "--width", "8", "--heads", "1",
        "--encoder-layers", "1", "--forecaster-layers", "1", "--window", "64", "--forecast-block", "2", "--steps", "3",
        "--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--seed", "2", "--warmup", "1",
        "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t"] + CORPUS
# The momentum of the old code (f4e58134) with the defaults --steps 166000 and --ema-tau 0.99995, at the first step,
# at step 75,000, at the middle step and at the last step.
OLD_RAMP = {1: 0.9999500003012048, 75000: 0.9999725903614458, 83000: 0.9999750000000001, 166000: 1.0}
STEPS = (1, 83000, 166000)


def test_the_default_ramp_keeps_the_values_of_the_old_code():
    args = train.parse_args([])
    assert args.ema_schedule == "ramp"
    assert {step: train.ema_tau_at(step, args) for step in OLD_RAMP} == OLD_RAMP


def test_a_constant_momentum_is_ema_tau_at_each_step():
    args = train.parse_args(["--ema-schedule", "constant"])
    assert [train.ema_tau_at(step, args) for step in STEPS] == [0.99995] * 3


@pytest.mark.parametrize("schedule", ["ramp", "constant"])
def test_ema_tau_0_stays_0_with_each_schedule(schedule):
    args = train.parse_args(["--ema-tau", "0", "--ema-schedule", schedule])
    assert [train.ema_tau_at(step, args) for step in STEPS] == [0.0] * 3


def test_the_value_loss_refuses_the_schedule(capsys):
    # The value loss has no teacher.
    with pytest.raises(SystemExit):
        train.parse_args(["--loss", "values", "--ema-schedule", "constant"])
    assert "--loss values reads no --ema-schedule" in capsys.readouterr().err


@pytest.fixture
def small_shuffle_buffer(monkeypatch):
    """A shuffle buffer of 64 windows (4,096 before #534): the stream reads less of the corpus before its first batch.
    The checks read no value of a row."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 64)


def weights(model):
    """Copies of the teacher weights and of the student weights, in the order of update_teacher."""
    parts = model.student_parts()
    return ([p.detach().clone() for name in parts for p in getattr(model, name).parameters()],
            [p.detach().clone() for part in parts.values() for p in part.parameters()])


# The ramp of --ema-tau 0.9 over 3 steps: 0.9 + 0.1 * step / 3.
@pytest.mark.parametrize("flags, taus", [
    (["--ema-tau", "0.9"], [0.9333333333333333, 0.9666666666666667, 1.0]),
    (["--ema-tau", "0.9", "--ema-schedule", "constant"], [0.9, 0.9, 0.9]),
    (["--ema-tau", "0"], [0.0, 0.0, 0.0]),
    (["--ema-tau", "0", "--ema-schedule", "constant"], [0.0, 0.0, 0.0])])
def test_the_teacher_update_uses_the_momentum_of_the_step(flags, taus, small_shuffle_buffer, tmp_path, monkeypatch):
    # At each step: teacher <- tau * teacher + (1 - tau) * student, with the tau of the column ema_tau. At tau 0, the
    # teacher copies the student.
    updates, update = [], M.Backbone.update_teacher

    def spy(model, tau):
        teacher, student = weights(model)
        update(model, tau)
        updates.append((tau, teacher, student, weights(model)[0]))
    monkeypatch.setattr(M.Backbone, "update_teacher", spy)
    torch.set_num_threads(1)
    train.main(TINY + ["--save-dir", str(tmp_path)] + flags)
    with open(tmp_path / "t_losses.csv") as f:
        assert [float(r["ema_tau"]) for r in csv.DictReader(f)] == taus
    assert [tau for tau, *_ in updates] == taus
    for tau, teacher, student, new in updates:
        for t, s, n in zip(teacher, student, new, strict=True):
            torch.testing.assert_close(n, tau * t + (1 - tau) * s, rtol=1e-6, atol=1e-7)
