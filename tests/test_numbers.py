"""The numbers of 3 training steps of a small model, for each loss and for the additions together
(2 channels, 8 horizons at the weights 1/2^i, L_align on the contrastive loss), of 3 steps of
each forecast head on the model of the align case, and of the B4 score of each head, against
stored numbers.

The stored numbers come from the code of 87d62f02 (gen_r7.py of round 7 of #534). In the same run, that code gives the
stored numbers of the test file before round 7, at its settings, within a relative 2e-6. A warmup of 1 step and an EMA
momentum of 0.9 let the optimizer step, the weight decay and the teacher update move the values. The numbers of step
3 read the second AdamW update (beta1 and beta2) and the teacher update of step 2. The columns and the row count must
be equal, and each value within a relative 5e-5. The tests run on the CPU: on a GPU, the last bits of a value change
with the model of the GPU. The ATen kernels with no vector instructions (ATEN_CPU_CAPABILITY=default) and the
compatible code of MKL (MKL_CBWR=COMPATIBLE) move a value by 3.5e-6 or less. One value is 0 in exact arithmetic: the
gap_latent of step 1 of timestral_contrastive, because the teacher is the student at step 1. Thus its stored value, a
rounding residue, changes with the kernels, as before round 7. The weakest change of the training that #497
measured, no weight decay, moves a value by 5.3e-3.

The model. Our backbone has the width 32 with 2 heads. At the widths 8 and 16, the other kernels above moved a value
by up to 0.38 and 3.9e-5, and at the width 32 by 3.1e-7 or less. The time of a step changes little with the width. The
Timestral backbone has the width 64 with 1 head of 64, the heads of its width (run C gives --heads 8).
Each stack has 1 encoder layer and 2 forecaster layers: in training, the first forecaster layer runs under a gradient
checkpoint, and the last one does not. The GRU of our patch encoder has 128 units at each width, and with the 1,024
projections of SIGReg it takes most of the time. Their time grows with the rows and the patches. Thus each recipe
holds the fewest rows of each kind, and the Timestral recipes have a window of 256 values: 16 patches, with forecast
blocks of 1 to 2 patches. Our backbone reads 1,024 values (another --window needs --arch timestral). The stream keeps
SHUFFLE draws in its shuffle buffer (data.SHUFFLE_WINDOWS), not 4,096. The seed of each recipe (SEED) gives, at each
step, 2 windows or more with targets, at 1 step or more a short series, and a mixup at step 1 or 2: as before #534, a
later step reads the AdamW update of a mixed batch. In run C and in the recipe with DropKey, a composite row has all
its parts off, thus its ARMA series or a free wave comes on (data.composite_row).

The corpus of tests/data has 2 small sources in the layout of GiftEvalPretrain: 3 hourly series,
and 3 yearly series that are shorter than 2 patches, thus they have no target. In the index, the
hourly source has 2 times the weight of the yearly source. Its last commit on the branch
experiments is ea755fc5.

The B4 score: score.py reads the 2 sources of the corpus as 2 configurations of GIFT-Eval.
m4_hourly has 3 windows of 1,452 values and a forecast of 48 values (3 patches). m4_yearly has 3
windows of 6 to 25 values, thus left padding, and a forecast of 6 values. The context is the training window of the
backbone: 1,024 values for our backbone, 256 for the Timestral backbone.

The Timestral backbone has the query tokens (#513): random forecast blocks, the pooled loss terms, and the latent
sphere by default after the code e2c14843. The recipes with --latent-sphere false have the backbone before the sphere.
The recipe timestral_run_c has the FLAGS of run C of #513, with the rate 3e-2 (run C: 1e-3). This rate moves the
RMSNorm scales before the sphere in 3 steps, thus the sphere moves the loss and sigreg_h by more than the tolerance.
The recipe timestral_run_c_sphere is the same recipe with the sphere, and test_sphere_moves_run_c checks that the
sphere moves a number of run C by more than the tolerance. The recipe timestral_contrastive_dropkey (#534) has DropKey
in the student: the recipes of the base have no DropKey in the Timestral backbone.

Each recipe of our backbone is a group of its own. The heads of the paper and their B4 scores are in the group of
align, and the Timestral recipes, the Timestral head and its B4 score are one group. The group of values starts first,
and test_sphere_moves_run_c, which reads only the stored numbers, is its last test: a worker takes its next group when
it starts the last test of its group, thus the group of align does not wait for the 6 s of values.
"""
import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
NUMBERS = json.loads((DATA / "numbers.json").read_text())
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
SMALL = ["--steps", "3", "--encoder-layers", "1", "--forecaster-layers", "2", "--device", "cpu",
         "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t", "--warmup", "1"] + CORPUS
SHUFFLE = 8
OURS = ["--width", "32", "--heads", "2"]
TIMESTRAL = ["--arch", "timestral", "--query-tokens", "--window", "256", "--width", "64"]
# 2 real rows, 1 composite row and 1 crossfade row
ROWS = ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25"]
EMA = ["--ema-tau", "0.9"]  # the latent losses: the teacher moves in 3 steps
# The defaults of the code of the paper runs. The numbers of the Timestral mix come from them. --mix paper sets them.
OLD_DEFAULTS = ["--dropkey", "0.7", "--time-scale-embedding", "learned"]
NO_SPHERE = ["--latent-sphere", "false"]   # the Timestral backbone before the sphere was its default
SPHERE = ["--latent-sphere", "true"]   # the default of --arch timestral from the code f2c21236
# The FLAGS of run C (window 32,768, width 256), with the window and the width of TIMESTRAL. Its batch of 8 rows has
# the kinds of rows of run C: 4 real rows, 2 forked ARMA rows, 1 composite row and 1 crossfade row.
RUN_C = TIMESTRAL + ["--covariates", "--rep-weight", "0", "--ema-schedule", "ramp", "--schedule", "linear", "--heads",
                     "8", "--late-queries", "off", "--batch-size", "8", "--arma-ratio", "0.25", "--composite-ratio",
                     "0.125", "--crossfade-ratio", "0.125", "--lr", "3e-2"]
RECIPES = {"align": OURS + ROWS + EMA + OLD_DEFAULTS,
           "contrastive": OURS + ["--loss", "contrastive"] + ROWS + EMA + OLD_DEFAULTS,
           # the paper mix: 2 real rows, 1 forked ARMA row and the 3 rows of 1 triplet, the fewest rows of this mix
           "values": OURS + ["--loss", "values", "--mix", "paper", "--arma-ratio", "0.25", "--horizons", "2",
                             "--batch-size", "6"],
           "additions": OURS + ["--loss", "contrastive", "--channels", "2", "--horizons", "8",
                                "--horizon-weights", "halving", "--align-weight", "5"] + ROWS + EMA + OLD_DEFAULTS,
           "timestral_align": TIMESTRAL + ROWS + EMA + NO_SPHERE,
           "timestral_contrastive": TIMESTRAL + ["--loss", "contrastive"] + ROWS + EMA + NO_SPHERE,
           "timestral_run_c": RUN_C + NO_SPHERE, "timestral_run_c_sphere": RUN_C + SPHERE,
           # 2 real rows, 2 forked ARMA rows, 3 composite rows and 1 crossfade row
           "timestral_contrastive_dropkey": TIMESTRAL + ["--loss", "contrastive", "--dropkey", "0.7", "--batch-size",
                                                         "8", "--arma-ratio", "0.25", "--composite-ratio", "0.375",
                                                         "--crossfade-ratio", "0.125"] + EMA + NO_SPHERE}
SEED = {"align": "19", "contrastive": "19", "values": "2", "additions": "1", "timestral_align": "3",
        "timestral_contrastive": "3", "timestral_run_c": "3", "timestral_run_c_sphere": "3",
        "timestral_contrastive_dropkey": "4"}
HEAD = ["--steps", "3", "--batch-size", "2", "--device", "cpu", "--run-name", "h"] + CORPUS
# The heads: (the backbone case, the head). The heads of the paper read the model of the align case.
HEADS = {**{head: ("align", head) for head in train_head.HEADS}, "timestral_resblock": ("timestral_align", "resblock")}
# The group of each recipe, and of the tests of each head: the group of its backbone case.
GROUP = {recipe: "timestral" if recipe.startswith("timestral") else recipe for recipe in RECIPES}
GROUP.update({head: GROUP[backbone] for head, (backbone, _) in HEADS.items()})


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
    the folder of a backbone case. gen_r7.py of #534 makes the stored numbers with this function."""
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        if case in RECIPES:
            train.main(RECIPES[case] + SMALL + ["--seed", SEED[case], "--save-dir", str(path)])
        else:
            backbone, head = HEADS[case]
            train_head.main(["--backbone", str(folder(backbone) / "t_final.pth"), "--head", head,
                             "--save-dir", str(path)] + HEAD)


def make_gift(path):
    """The 2 sources of the corpus in the layout of GIFT-Eval in ``path``: m4_hourly and m4_yearly. The import of
    datasets is here: only the groups with a B4 score need it."""
    import datasets
    for source, name in (("tiny_hourly", "m4_hourly"), ("tiny_yearly", "m4_yearly")):
        arrow = DATA / "corpus" / source / "data-00000-of-00001.arrow"
        datasets.Dataset.from_file(str(arrow)).save_to_disk(str(path / name))
    return path


def score_b4(backbone, head, gift, out):
    """The all_results.csv of the B4 score of a head on the 2 configurations of make_gift. The import of score is here:
    only the groups with a B4 score need it."""
    import score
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


@pytest.mark.parametrize("recipe", [pytest.param(r, marks=pytest.mark.group(GROUP[r], first=r == "values"))
                                    for r in RECIPES])   # first: the recipe with the most CPU time
def test_numbers(recipe, trained):
    # A loss term at 0 is a step with no target: such numbers would test less.
    assert all(float(e[k]) for e in NUMBERS[recipe] for k in e if k.startswith(("l_", "val_err", "sigreg")))
    check(trained(recipe) / "t_losses.csv", NUMBERS[recipe])


@pytest.mark.group(GROUP["values"])   # a short last test: a worker takes its next group when it starts its last test
def test_sphere_moves_run_c():
    """The only difference between the 2 recipes of run C is the sphere, and the sphere moves a number of
    numbers.json by more than the tolerance. Thus test_numbers[timestral_run_c_sphere] finds a missing sphere."""
    assert RECIPES["timestral_run_c"] == RUN_C + NO_SPHERE and RECIPES["timestral_run_c_sphere"] == RUN_C + SPHERE
    assert SEED["timestral_run_c"] == SEED["timestral_run_c_sphere"]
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
