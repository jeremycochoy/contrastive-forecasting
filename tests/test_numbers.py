"""The numbers of 3 training steps of a small model, for each loss and for the additions together
(2 channels, 8 horizons at the weights 1/2^i, L_align on the contrastive loss), of 3 steps of
each forecast head on the model of the align case, and of the B4 score of each head, against
stored numbers.

The stored numbers come from the code of 87d62f02 (gen_sizes.py of #534, a copy of gen_r7.py of round 7). In the same
run, that code gives the stored numbers of the test file before the sizes of tests/sizes.py (bd8da64e2), at its
settings, bit for bit. A warmup of 1 step and an EMA momentum of 0.9 let the optimizer step, the weight decay and the
teacher update move the values. The numbers of step 3 read the second AdamW update (beta1 and beta2) and the teacher
update of step 2. The columns and the row count must be equal, and each value within a relative 5e-5. The tests run on
the CPU: on a GPU, the last bits of a value change with the model of the GPU. The ATen kernels with no vector
instructions (ATEN_CPU_CAPABILITY=default) and the compatible code of MKL (MKL_CBWR=COMPATIBLE) move a value by 9.0e-6
or less (the test file before the sizes: 2.0e-5, on the same host). One value is 0 in exact arithmetic: the gap_latent
of step 1 of timestral_contrastive, because the teacher is the student at step 1. Thus its stored value, a rounding
residue, changes with the kernels, as before round 7. The weakest change of the training that #497 measured, no weight
decay, moves a value by 7.9e-3.

The model. Our backbone has the width 32 with 2 heads. At the widths 8 and 16, the other kernels above moved a value by
up to 0.38 and 3.9e-5, and at the width 32 by 3.1e-7 or less (also with the sizes below). The time of a step changes
little with the width. The Timestral backbone has the width 64 with 1 head of 64, the heads of its width (run C gives
--heads 8). Each stack has 1 encoder layer and 2 forecaster layers: in training, the first forecaster layer runs under a
gradient checkpoint, and the last one does not. The GRU of our patch encoder runs 1 step for each value of a patch, and
with the projections of SIGReg it takes most of the time. Their time grows with the rows and the patches. Thus each
recipe holds the fewest rows of each kind, and the Timestral recipes have a window of 256 values: 16 patches, with
forecast blocks of 1 to 2 patches. Our backbone reads 1,024 values (another --window needs --arch timestral). The stream
keeps SHUFFLE draws in its shuffle buffer (data.SHUFFLE_WINDOWS), not 4,096.

The sizes. The GRU has 13 units in each direction and SIGReg draws 29 projections (UNITS and PROJECTIONS, set with
tests/sizes.py), in place of the 128 and 1,024 of the code: no code path reads the 2 sizes. No other dimension of a
case that reads them has the value 13, 26 (the 2 directions), 39 (the 3 gates) or 29. Thus a code that mixes 2
dimensions stops or gives other numbers. The recipe align_code is the recipe align with the sizes of the code and the
seed of align before the sizes: its 3 stored rows are the 3 rows of align before the sizes, bit for bit. Thus it finds a
fault of the code at these sizes only, for example a limit above the small sizes, also in the AdamW update and the
teacher update that the steps 2 and 3 read.

The seed of each recipe (SEED) gives, at each step, 2 windows or more with targets, at 1 step or more a short series,
and a mixup at step 1 or 2: as before #534, a later step reads the AdamW update of a mixed batch. As before #534, a
recipe of our backbone (additions) and a Timestral recipe (timestral_contrastive) have a mixup at the steps 2 and 3
(test_the_seeds_give_a_mixup_at_step_3_and_2_mixup_steps_in_sequence). In run C and in the recipe with DropKey, a
composite row has all its parts off, thus its ARMA series or a free wave comes on (data.composite_row). With the stream
in the main thread (the batches of the 3 steps only), each case runs each line and each branch of the code files that it
ran before the sizes. The seed of values gives each patch size (8 to 128), a step with the size 16 and a step without it
(the draw of the paper reads the rows of the size 16, else of the largest group), and the size 128 at 1 step only: the
GRU runs 134 steps on a patch of 128 values.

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
it starts the last test of its group, thus the group of align does not wait for the 3 s of CPU time of values.
"""
import contextlib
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
from sizes import sizes  # noqa: E402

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
RECIPES["align_code"] = RECIPES["align"]   # with the sizes of the code (CODE_SIZES)
SEED = {"align": "347", "contrastive": "347", "values": "1", "additions": "54", "timestral_align": "15",
        "timestral_contrastive": "20", "timestral_run_c": "3", "timestral_run_c_sphere": "3",
        "timestral_contrastive_dropkey": "50", "align_code": "19"}
# The sizes of the recipes (tests/sizes.py): a GRU of 13 units in each direction, and 29 projections of SIGReg. No other
# dimension of a case that reads them has the value 13, 26 (the 2 directions), 39 (the 3 gates) or 29.
UNITS, PROJECTIONS = 13, 29
CODE_SIZES = ("align_code",)   # the recipes at the sizes of the code: 128 units and 1,024 projections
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


def sizes_of(case):
    """The sizes of a case, in a block: those of the code for a recipe of CODE_SIZES, else UNITS and PROJECTIONS."""
    return contextlib.nullcontext() if case in CODE_SIZES else sizes(UNITS, PROJECTIONS)


def train_case(case, path, folder):
    """Train a case into the folder ``path``: a recipe, or a head on the save of its backbone case. folder(case) gives
    the folder of a backbone case. gen_sizes.py of #534 makes the stored numbers with this function."""
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch, sizes_of(case):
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
    with sizes(UNITS, PROJECTIONS):   # the backbone of each head has the sizes of the recipes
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


@pytest.mark.group(GROUP["values"])   # reads only the stored numbers
def test_the_seeds_give_a_mixup_at_step_3_and_2_mixup_steps_in_sequence():
    """A mixup at step 3 in a recipe of our backbone and in a Timestral recipe, and at 2 steps in sequence in a
    Timestral recipe with --loss contrastive: thus a fault that drops the mixup of step 3, or of a step after a mixup,
    changes the numbers (review 1 of PR #536). Each recipe has a mixup at step 1 or 2."""
    mixups = {recipe: "".join(row["mixup_applied"] for row in NUMBERS[recipe]) for recipe in RECIPES}
    timestral = {recipe for recipe in RECIPES if recipe.startswith("timestral")}
    assert any(mixups[recipe][2] == "1" for recipe in set(RECIPES) - timestral)
    assert any(mixups[recipe][2] == "1" for recipe in timestral)
    assert any("11" in mixups[recipe] for recipe in timestral if "contrastive" in RECIPES[recipe])
    assert all("1" in mixup[:2] for mixup in mixups.values())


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
