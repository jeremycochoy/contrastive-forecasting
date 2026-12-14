"""--init-from <save> (#513): a second stage. A new run starts at step 0 from all the weights of a save, the EMA teacher
included, with a new AdamW, the rates from step 0, a new stream and new row counts. A save of another model stops the
run. The 2 stages are small and run on the CPU. The first stage has synthetic rows only. The second stage adds rows of
the corpus of the tests with --covariates, as the target run of README.md."""
import csv
import re
import shlex
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
SMALL = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant --window 256 "
         "--width 32 --heads 2 --encoder-layers 1 --forecaster-layers 1 --batch-size 8 --device cpu").split()
# 3 steps on 2 forked ARMA rows, 3 composite rows and 3 crossfade rows. With this rate and this momentum, the student,
# the teacher and the init have different weights.
FIRST = SMALL + ("--arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --steps 3 --warmup 1 --lr 1e-2 "
                 "--ema-tau 0.9 --run-name first").split()
# 6 steps on 4 rows of the corpus, 2 forked ARMA rows, 1 composite row and 1 crossfade row, and their rates.
SECOND = SMALL + ("--covariates --arma-ratio 0.25 --composite-ratio 0.125 --crossfade-ratio 0.125 --seed 1 --steps 6 "
                  f"--warmup 4 --schedule linear --run-name second --data-root {DATA / 'corpus'} "
                  f"--data-index {DATA / 'index.json.gz'}").split()
REAL, SYNTHETIC = 4, 3       # the rows that a step of SECOND adds to the row counts
RATES = [2.5e-4, 5e-4, 7.5e-4, 1e-3, 5e-4, 0.0]


class Stop(Exception):
    """The end of a run before its last step."""


@pytest.fixture(autouse=True)
def small_shuffle_buffer(monkeypatch):
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 64)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The last save of the first stage."""
    folder = tmp_path_factory.mktemp("first")
    train.main(FIRST + ["--save-dir", str(folder)])
    return folder / "first_final.pth"


@pytest.fixture
def adamw(monkeypatch):
    """(the rate, the count of the weights that have a state) before each AdamW step of a test."""
    seen, build = [], train.build

    def spy(args, device):
        model, opt = build(args, device)
        opt.register_step_pre_hook(lambda opt, *_: seen.append((opt.param_groups[0]["lr"], len(opt.state))))
        return model, opt
    monkeypatch.setattr(train, "build", spy)
    return seen


def load(path):
    return torch.load(path, weights_only=False)


# ----------------------------------------------------------------------------- the start

def forward_pass(model, x):
    """The latents of a pass on the rows x: h and e of the student, the query tokens, then h of the teacher."""
    ids = torch.zeros(len(x), dtype=torch.long)
    x_norm = model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    xr = model.inputs(x_norm, ids, ids, pad=model.rev_norm.pad_mask)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)                     # the same random forecast blocks in each pass
        _, h, e = model(xr, pad)
        return h, e, train.query_forecasts(model, h, pad)[0], model.teacher(xr, pad)


def test_the_first_forward_pass_is_that_of_the_saved_model(first, tmp_path, monkeypatch):
    passes = []

    def first_step(model, x, *args):
        passes.append((x, forward_pass(model, x)))
        raise Stop
    monkeypatch.setattr(train, "latent_objective", first_step)
    for flags in (["--init-from", str(first)], []):
        with pytest.raises(Stop):
            train.main(SECOND + flags + ["--save-dir", str(tmp_path)])
    (x, latents), (x_new, _) = passes
    saved = forward_pass(M.load_backbone(first), x)
    assert all(torch.equal(a, b) for a, b in zip(latents, saved, strict=True))
    assert not torch.equal(saved[0], saved[3])   # the teacher has its own weights in the save
    assert torch.equal(x, x_new)                 # the batch of step 1 is that of a run with no --init-from


def test_the_run_starts_at_step_0_with_a_new_adamw_new_rates_and_a_new_stream(first, adamw, tmp_path, monkeypatch):
    streams, batches = [], data.batches

    def spy(*args, **kwargs):
        streams.append((kwargs["seed"], kwargs["position"]))
        return batches(*args, **kwargs)
    monkeypatch.setattr(data, "batches", spy)
    train.main(SECOND + ["--init-from", str(first), "--save-dir", str(tmp_path)])
    assert streams == [(1, 0)]                   # --seed, and no row read before
    assert adamw[0][1] == 0 and [lr for lr, _ in adamw] == pytest.approx(RATES)
    log = csv.DictReader((tmp_path / "second_losses.csv").read_text().splitlines())
    assert [[int(r[k]) for k in ("step", "hf_rows_consumed", "synth_rows_consumed")] for r in log] == [
        [step, REAL * step, SYNTHETIC * step] for step in range(1, 7)]
    state = load(tmp_path / "second_final_optimizer.pth")
    assert {int(s["step"]) for s in state["optimizer_state_dict"]["state"].values()} == {state["step"]} == {6}


# ----------------------------------------------------------------------------- the stop and the resume

def test_a_stop_and_a_resume_give_the_rates_and_the_weights_of_a_run_with_no_stop(first, adamw, tmp_path, monkeypatch):
    """The stop is after the save of step 2, in the warmup. A resumed run reads new rows from its position (README.md,
    Saves and resume). Here the rows of each step come from the position of the step, thus the 2 runs read the same
    rows. Each save of the new run holds the file of --init-from, also after the resume. A run with no --init-from holds
    None."""
    batches, save = data.batches, train.save

    def rows_of_the_position(*args, position, **kwargs):
        while True:
            yield next(batches(*args, position=position, **kwargs))
            position += REAL

    def save_and_stop(*args):
        save(*args)
        raise Stop
    monkeypatch.setattr(data, "batches", rows_of_the_position)
    start = SECOND + ["--init-from", str(first), "--save-at", "2", "--save-dir"]
    train.main(start + [str(tmp_path / "whole")])
    whole = adamw[:]
    adamw.clear()
    parts = tmp_path / "parts"
    with monkeypatch.context() as patch, pytest.raises(Stop):
        patch.setattr(train, "save", save_and_stop)
        train.main(start + [str(parts)])
    assert len(adamw) == 2
    train.main(SECOND + ["--resume", str(parts / "second_0k.pth"), "--save-dir", str(parts)])
    assert adamw == whole and [lr for lr, _ in whole] == pytest.approx(RATES)
    ends = [tmp_path / "whole" / "second_final", parts / "second_r2_final"]
    a, b = (load(f"{end}.pth") for end in ends)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    a, b = (load(f"{end}_optimizer.pth")["optimizer_state_dict"]["state"] for end in ends)
    assert a.keys() == b.keys() and all(torch.equal(a[i][k], b[i][k]) for i in a for k in a[i])
    for name in ("whole/second_0k", "whole/second_final", "parts/second_0k", "parts/second_r2_final"):
        assert load(tmp_path / f"{name}_optimizer.pth")["init_from"] == str(first)
    assert load(first.with_name("first_final_optimizer.pth"))["init_from"] is None


# ----------------------------------------------------------------------------- the errors

def test_init_from_refuses_a_resume(capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--init-from", "a_80k.pth", "--resume", "b_5k.pth"])
    assert "--init-from starts a new run, and --resume continues a run" in capsys.readouterr().err


def error_of_init(save, flags, folder, monkeypatch):
    """The error of an --init-from that stops before the stream starts and before the run writes a file."""
    def stream(*args, **kwargs):
        raise AssertionError("the stream starts")
    monkeypatch.setattr(data, "batches", stream)
    with pytest.raises((SystemExit, RuntimeError)) as stop:
        train.main(SECOND + flags.split() + ["--init-from", str(save), "--save-dir", str(folder)])
    assert not list(folder.iterdir())
    return str(stop.value)


@pytest.mark.parametrize("flags, save_has, command_has", [
    ("--width 64", "--width 32", "--width 64"),
    ("--encoder-layers 2 --conv-kernel 0", "--encoder-layers 1 --conv-kernel 3", "--encoder-layers 2 --conv-kernel 0"),
    ("--time-scale-embedding learned", "--time-scale-embedding zero", "--time-scale-embedding learned"),
    # The next flags change no shape of a weight.
    ("--heads 4", "--heads 2", "--heads 4"),
    ("--window 512", "--forecast-block 2 --window 256", "--forecast-block 4 --window 512"),
    ("--dropkey 0.7", "--dropkey 0.0", "--dropkey 0.7"),
    ("--mup true", "--mup false", "--mup true")])
def test_a_save_of_other_model_flags_stops(flags, save_has, command_has, first, tmp_path, monkeypatch):
    error = error_of_init(first, flags, tmp_path, monkeypatch)
    assert f"--init-from {first}: the save has {save_has}, and the command has {command_has}." in error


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
