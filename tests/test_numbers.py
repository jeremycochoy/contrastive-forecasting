"""The numbers of 3 training steps of a small model, for each loss and for the additions together
(2 channels, 8 horizons at the weights 1/2^i, L_align on the contrastive loss), of 3 steps of
each forecast head on the model of the align case, and of the B4 score of each head, against
stored numbers.

The stored numbers come from the code of the paper runs: the parity tool of #497 showed that this
code gives them bit for bit. A warmup of 1 step and an EMA momentum of 0.9 let the optimizer step,
the weight decay and the teacher update move the values (in the warmup of 10,000 steps a change
of the weight decay moves no bit). The columns and the row count must be equal, and each value
within a relative 5e-5: another CPU kernel sums in another order (up to 8.1e-7). The weakest
change of the training that #497 measured, no weight decay, moves a value by 1.7e-4. The tests run
on the CPU: on a GPU, the last bits of a value change with the model of the GPU.

The corpus of tests/data has 2 small sources in the layout of GiftEvalPretrain: 3 hourly series,
and 3 yearly series that are shorter than 2 patches, thus they have no target. In the index, the
hourly source has 2 times the weight of the yearly source. The corpus, its index and the numbers
come from the old code, which these tests can not run again. Its last commit on the branch
experiments is ea755fc5.

The B4 score: score.py reads the 2 sources of the corpus as 2 configurations of GIFT-Eval.
m4_hourly has 3 windows of 1,452 values and a forecast of 48 values (3 patches). m4_yearly has 3
windows of 6 to 25 values, thus left padding, and a forecast of 6 values. The rows of
all_results.csv come from the code of the branch experiments at abdfdf0d, before #513 changed
score.py.

The Timestral backbone with the query tokens (#513) has no paper run. Its numbers come from the code of
#513 with the forecast blocks of 1 to 8 patches, the pooled loss terms and the fused kernel of the
attention: the training of each loss, the resblock head and its B4 score. They stop a change of these
numbers that nobody wants.

The Timestral backbone has the latent sphere by default after the code e2c14843. The recipes with
--latent-sphere false have the numbers of the code before. The recipe timestral_run_c has the FLAGS of
run C of #513 at the size of SMALL, with the rate 3e-2. Its numbers come from the code of run C (e2c14843).

The recipe timestral_run_c_sphere is the same recipe with the sphere. Its numbers come from the code of the
sphere runs (f2c21236). At init, the RMSNorm before the sphere gives the norm sqrt(width), thus the sphere
changes no number of step 1. At the rate 1e-3 of run C, the sphere moves each number by 2.9e-5 or less, below
the tolerance. The rate 3e-2 moves the RMSNorm scales a maximum of 5e-2 from 1 in 3 steps. Then the sphere
moves the loss and sigreg_h by more than the tolerance (a maximum of 1.6e-3).

test_sphere_moves_run_c checks that the sphere moves a number of run C by more than the tolerance. The ATen
kernels with no vector instructions (ATEN_CPU_CAPABILITY=default) move a number of the 2 recipes by 4.2e-6 or
less.

#534 keeps the recipes, the heads, the checks and the stored numbers of before, and adds the recipe
timestral_contrastive_dropkey, with the numbers of the code of 87d62f02 (proofs/numbers/gen_numbers.py of #534). The
numbers of step 3 read the second AdamW update (beta1 and beta2) and the teacher update of step 2. Each recipe trains
in a worker of its own. The heads of the paper and their B4 scores are in the group of align, and the Timestral head
and its B4 score are in the group of timestral_align.
"""
import csv
import json
import math
import sys
from pathlib import Path

import datasets
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import score  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
NUMBERS = json.loads((DATA / "numbers.json").read_text())
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# A case holds the fewest rows of each kind: the GRU of the patch encoder takes most of the time,
# and its time grows with the rows. The width changes the time little, and at width 16 a value
# moved by 1.7e-3 from one CPU kernel to another. Seed 2 gives, at each step of each case,
# 2 rows or more with targets, and at 1 step or more a short series and a mixup.
SMALL = ["--steps", "3", "--seed", "2", "--width", "128", "--encoder-layers", "1",
         "--forecaster-layers", "2", "--device", "cpu", "--log-every", "1", "--save-every", "1000",
         "--save-at", "", "--run-name", "t", "--warmup", "1"] + CORPUS
# 2 real rows, 1 composite row and 1 crossfade row
ROWS = ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25"]
EMA = ["--ema-tau", "0.9"]  # the latent losses: the teacher moves in 3 steps
# The defaults of the code of the paper runs. The numbers of the Timestral mix come from them. --mix paper sets them.
OLD_DEFAULTS = ["--dropkey", "0.7", "--time-scale-embedding", "learned"]
NO_SPHERE = ["--latent-sphere", "false"]   # the Timestral backbone before the sphere was its default
SPHERE = ["--latent-sphere", "true"]   # the default of --arch timestral from the code f2c21236
# The FLAGS of run C (window 32,768, width 256), with a window of 256 values (16 patches) and the model of SMALL. The
# batch of 64 rows keeps the synthetic rows of run C: 2 forked ARMA, 4 composite and 5 crossfade rows. The rate 3e-2
# (run C: 1e-3) moves the RMSNorm scales before the sphere, thus the sphere moves the numbers (test_sphere_moves_run_c).
RUN_C = ["--arch", "timestral", "--query-tokens", "--covariates", "--rep-weight", "0", "--ema-schedule", "ramp",
         "--schedule", "linear", "--heads", "8", "--late-queries", "off", "--window", "256", "--batch-size", "64",
         "--arma-ratio", "0.03125", "--composite-ratio", "0.0625", "--crossfade-ratio", "0.078125", "--lr", "3e-2"]
RECIPES = {"align": ROWS + EMA + OLD_DEFAULTS, "contrastive": ["--loss", "contrastive"] + ROWS + EMA + OLD_DEFAULTS,
           # the paper mix: 2 real rows, 1 forked ARMA row and the 3 rows of 1 triplet
           "values": ["--loss", "values", "--mix", "paper", "--arma-ratio", "0.25", "--horizons", "2",
                      "--batch-size", "6"],
           "additions": ["--loss", "contrastive", "--channels", "2", "--horizons", "8",
                         "--horizon-weights", "halving", "--align-weight", "5"] + ROWS + EMA + OLD_DEFAULTS,
           "timestral_align": ["--arch", "timestral", "--query-tokens"] + ROWS + EMA + NO_SPHERE,
           "timestral_contrastive": ["--arch", "timestral", "--query-tokens", "--loss", "contrastive"] + ROWS + EMA +
           NO_SPHERE,
           "timestral_run_c": RUN_C + NO_SPHERE, "timestral_run_c_sphere": RUN_C + SPHERE,
           # #534: the recipe timestral_contrastive with DropKey in the student, and 2 real rows, 2 forked ARMA rows, 3
           # composite rows and 1 crossfade row. The recipes of the base have no DropKey in the Timestral backbone.
           "timestral_contrastive_dropkey": ["--arch", "timestral", "--query-tokens", "--loss", "contrastive",
                                             "--dropkey", "0.7", "--batch-size", "8", "--arma-ratio", "0.25",
                                             "--composite-ratio", "0.375", "--crossfade-ratio", "0.125"] + EMA +
           NO_SPHERE}
HEAD = ["--steps", "3", "--batch-size", "4", "--device", "cpu", "--run-name", "h"] + CORPUS
# The heads: (the backbone case, the head). The heads of the paper read the model of the align case.
HEADS = {**{head: ("align", head) for head in train_head.HEADS}, "timestral_resblock": ("timestral_align", "resblock")}
# The group of the tests of each head: the group of its backbone case.
GROUP = {head: backbone for head, (backbone, _) in HEADS.items()}


def close(a, b):
    try:
        return math.isclose(float(a), float(b), rel_tol=5e-5)
    except ValueError:
        return a == b


def check(losses_csv, expected):
    with open(losses_csv) as f:
        rows = list(csv.DictReader(f))
    assert [list(r) for r in rows] == [list(r) for r in expected]
    assert all(close(r[k], e[k]) for r, e in zip(rows, expected) for k in e)


def train_case(case, path, folder):
    """Train a case into the folder ``path``: a recipe, or a head on the save of its backbone case. folder(case) gives
    the folder of a backbone case. proofs/numbers/gen_numbers.py of #534 makes the stored numbers with this function."""
    torch.set_num_threads(1)
    if case in RECIPES:
        train.main(RECIPES[case] + SMALL + ["--save-dir", str(path)])
    else:
        backbone, head = HEADS[case]
        train_head.main(["--backbone", str(folder(backbone) / "t_final.pth"), "--head", head,
                         "--save-dir", str(path)] + HEAD)


def make_gift(path):
    """The 2 sources of the corpus in the layout of GIFT-Eval in ``path``: m4_hourly and m4_yearly."""
    for source, name in (("tiny_hourly", "m4_hourly"), ("tiny_yearly", "m4_yearly")):
        arrow = DATA / "corpus" / source / "data-00000-of-00001.arrow"
        datasets.Dataset.from_file(str(arrow)).save_to_disk(str(path / name))
    return path


def score_b4(backbone, head, gift, out):
    """The all_results.csv of the B4 score of a head on the 2 configurations of make_gift."""
    torch.set_num_threads(1)
    score.main(["--backbone", str(backbone), "--head", str(head), "--configs", "^m4_(hourly|yearly)/short$",
                "--data", str(gift), "--out", str(out), "--device", "cpu",
                "--decode", "ours"])   # the decode before #518
    return out / "all_results.csv"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """trained(case): the folder of the 3 steps of a case: a recipe, or a head on the model of its backbone case. Each
    case trains one time in a worker."""
    folders = {}

    def folder(case):
        if case not in folders:
            path = tmp_path_factory.mktemp(case)
            train_case(case, path, folder)
            folders[case] = path
        return folders[case]
    return folder


@pytest.fixture(scope="module")
def gift(tmp_path_factory):
    return make_gift(tmp_path_factory.mktemp("gift"))


@pytest.mark.parametrize("recipe", [pytest.param(r, marks=pytest.mark.group(r)) for r in RECIPES])
def test_numbers(recipe, trained):
    # A loss term at 0 is a step with no target: such numbers would test less.
    assert all(float(e[k]) for e in NUMBERS[recipe] for k in e if k.startswith(("l_", "val_err", "sigreg")))
    check(trained(recipe) / "t_losses.csv", NUMBERS[recipe])


@pytest.mark.group("timestral_run_c_sphere")
def test_sphere_moves_run_c():
    """The only difference between the 2 recipes of run C is the sphere, and the sphere moves a number of
    numbers.json by more than the tolerance. Thus test_numbers[timestral_run_c_sphere] finds a missing sphere."""
    assert RECIPES["timestral_run_c"] == RUN_C + NO_SPHERE and RECIPES["timestral_run_c_sphere"] == RUN_C + SPHERE
    pairs = zip(NUMBERS["timestral_run_c"], NUMBERS["timestral_run_c_sphere"])
    assert not all(close(a[k], b[k]) for a, b in pairs for k in a)


@pytest.mark.parametrize("head", [pytest.param(h, marks=pytest.mark.group(GROUP[h])) for h in HEADS])
def test_head_numbers(head, trained):
    check(trained(head) / "h_losses.csv", NUMBERS[head])


@pytest.mark.filterwarnings("ignore::FutureWarning")   # as score.py: pandas gives a warning for the frequency names
@pytest.mark.parametrize("head", [pytest.param(h, marks=pytest.mark.group(GROUP[h])) for h in HEADS])
def test_b4_numbers(head, trained, gift, tmp_path, monkeypatch):
    monkeypatch.setenv("GIFT_EVAL", str(gift))   # score.main sets it: monkeypatch cancels the change after the test
    results = score_b4(trained(HEADS[head][0]) / "t_final.pth", trained(head) / "h_final.pth", gift, tmp_path / "out")
    check(results, NUMBERS["b4"][head])
