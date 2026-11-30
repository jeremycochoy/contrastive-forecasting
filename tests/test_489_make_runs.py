"""#489: the run scripts of dark green on the data mix of the Timestral composite run, and of
its cooldown (reports/2026-11-29_dark_green_timestral_data/scripts/make_runs.py).

Each script must be the script of a dark green run with only the data flags, the run name,
the paths and the header changed. The tests write the 2 run folders in a temp folder,
compare each script with its dark green script line by line, and run the dry run of each.
"""
import importlib.util
import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "reports" / "2026-11-29_dark_green_timestral_data" / "scripts"
TRAIN_PY = (REPO_ROOT / "experiments" / "2026-04-27_freq-embedding" / "scripts" / "train.py")
CODE, BOX = "code_0123abcd", "/workspace/hp64"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mr = load(SCRIPTS / "make_runs.py", "make_runs_489")
RUN, REF = "g166b_w320e6f6_timestral_mix", mr.AB.REF
NAMES = [RUN, RUN + "_cd125to1em6"]
REFERENCES = dict(zip(NAMES, [REF, REF + "_cd125to1em6"]))
# The data flags of dark green, and those of the run.
OLD_DATA = [("--synth-kind", "forked-arma"), ("--mix-ratio", "0.0078125"),
            ("--crossfade-triplets", "1")]
NEW_DATA = [("--synth-kind", "composite"), ("--mix-ratio", "0.1"),
            ("--crossfade-ratio", "0.1"), ("--crossfade-parents", "all")]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("box_train")
    mr.main(["--code", CODE, "--out", str(out)])
    return out


def reference(name, kind="run"):
    """The text of the dark green script of a run."""
    folder = next(scripts for run, _, scripts in mr.RUNS if run == name)
    return (folder / f"{kind}_{REFERENCES[name]}.sh").read_text()


def script(runs, name, kind="run"):
    return (runs / name / f"{kind}_{name}.sh").read_text()


def split(text):
    """(the flags of the ARGS block as pairs, the other lines with no comment line)."""
    lines = text.split("\n")
    start = lines.index("ARGS=(") + 1
    end = lines.index(")", start)
    flags = [tuple(line.split(maxsplit=1)) for line in lines[start:end]]
    return flags, [line for line in lines[:start] + lines[end:] if not line.startswith("#")]


@pytest.mark.parametrize("name", NAMES)
def test_only_the_data_flags_change_in_the_flags(runs, name):
    old, new = split(reference(name))[0], split(script(runs, name))[0]
    assert all(flag in old for flag in OLD_DATA) and all(flag in new for flag in NEW_DATA)
    assert [f for f in old if f not in OLD_DATA] == [f for f in new if f not in NEW_DATA]


@pytest.mark.parametrize("name", NAMES)
def test_only_the_name_and_the_paths_change_out_of_the_flags(runs, name):
    old, new = split(reference(name))[1], split(script(runs, name))[1]
    assert len(old) == len(new)
    changed = [line for before, line in zip(old, new) if before != line]
    want = [f'R="${{R:-{BOX}/{name}}}"', f'WT="${{WT:-{BOX}/{CODE}}}"', f'NAME="{name}"']
    if name != RUN:
        want.append(f'INIT="$R/init/{RUN}_125k.pth"  # the save the cooldown starts from')
    assert changed == want


@pytest.mark.parametrize("name", NAMES)
def test_the_header_names_the_run_and_the_dark_green_run(runs, name):
    comments = [line for line in script(runs, name).split("\n") if line.startswith("# ")]
    assert comments[0].startswith(f"# {name}: ") and "#489" in comments[0]
    assert f"# The run {REFERENCES[name]} with the data flags only" in comments[1]
    assert comments[3:] == [line for line in reference(name).split("\n")
                            if line.startswith("# ")][-len(comments[3:]):]


@pytest.mark.parametrize("name", NAMES)
def test_the_supervisor_is_the_dark_green_supervisor(runs, name):
    want = reference(name, "supervise").replace(REFERENCES[name], name)
    assert script(runs, name, "supervise") == want and name in want
    assert all((runs / name / sub).is_dir() for sub in ("ckpt", "logs"))
    assert (runs / name / "init").is_dir() == (name != RUN)


def dry_run(runs, name, tmp_path):
    """(the environment words, the trainer arguments) of the dry run of a script."""
    env = dict(os.environ, ABC_GIFT_DRY_RUN="1", BB_GPU="0", R=str(tmp_path), WT="/code")
    out = subprocess.run(["bash", str(runs / name / f"run_{name}.sh")], capture_output=True,
                         text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    words = shlex.split(out.stdout.strip().splitlines()[-1])
    cut = words.index("python3")
    return words[:cut], words[cut + 3:]


@pytest.fixture(scope="module")
def trainer():
    return load(TRAIN_PY, "train_489")


@pytest.mark.parametrize("name", NAMES)
def test_the_trainer_takes_the_command(runs, name, tmp_path, trainer):
    _, argv = dry_run(runs, name, tmp_path)
    args = trainer.parse_args(argv)
    trainer.check_crossfade_parents(args)
    trainer.check_gift_pretrain(args)
    trainer.check_lr_schedule(args)
    assert (args.batch_size, args.total_steps, args.seed) == (256, 166000, 20260520)
    assert (args.save_every, args.extra_save_steps) == (5000, "250,1000,166000")
    assert (args.mixup_p, args.gift_pretrain, args.run_name) == (0.3, True, name)
    assert args.save_dir == str(tmp_path / "ckpt")


def test_the_training_keeps_the_rate_of_dark_green(runs, tmp_path, trainer):
    args = trainer.parse_args(dry_run(runs, RUN, tmp_path)[1])
    assert (args.lr, args.lr_final, args.lr_warmup_steps) == (1e-3, 1e-3, 10000)
    assert args.lr_decay_start == 0 and args.resume is None


def test_the_cooldown_takes_the_rate_from_1e3_at_125k_to_1e6_at_166k(runs, tmp_path, trainer):
    args = trainer.parse_args(dry_run(runs, NAMES[1], tmp_path)[1])
    for step, rate in ((125000, 1e-3), (125000 + 4114, 5e-4), (166000, 1e-6)):
        now = trainer.scheduled_lr(step, args.lr, args.lr_final, args.total_steps,
                                   args.lr_warmup_steps, args.lr_decay_shape,
                                   args.lr_decay_start, args.lr_half_life)
        assert now == pytest.approx(rate, rel=1e-3)


def test_the_cooldown_starts_from_the_125k_save_of_the_training(runs, tmp_path):
    _, argv = dry_run(runs, NAMES[1], tmp_path)
    assert argv[argv.index("--resume") + 1] == str(tmp_path / "init" / f"{RUN}_125k.pth")


def test_the_generator_does_not_write_over_a_run_folder(runs):
    with pytest.raises(FileExistsError):
        mr.main(["--code", CODE, "--out", str(runs)])
