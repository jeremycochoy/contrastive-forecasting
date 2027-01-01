"""The numbers of 2 training steps of small models against stored numbers: each loss of our backbone, the additions
together (2 channels, 8 horizons at the weights 1/2^i, L_align at the weight 5 on the contrastive loss), the
Moirai-style value loss, the Timestral backbone with the query tokens, and the 2 recipes of run C (3 steps, with and
without the latent sphere). Also 2 steps of each forecast head (the heads of the paper on the model of the align case,
the Timestral head on the model of timestral_align), and the B4 score of each head.

The sizes (#534). Our backbone has the width 32, 1 encoder layer and 2 forecaster layers (additions: 1). The GRU of its
patch encoder has 128 hidden units at each width and reads the 64 patches of each window: thus the windows set the time
of our backbone, and each recipe of our backbone has 2 rows. The Timestral backbone has the width 64 (1 head of 64
values, run C: 8 heads), 1 encoder layer and 2 forecaster layers. timestral_align has the window of 1,024 values (64
patches) and forecast blocks of 1 to 8 patches, the default at 1,024 values, as before #534: the B4 score of its head
reads this window. The other Timestral recipes have a window of 256 values (16 patches), and timestral_contrastive has
blocks of 1 to 8 patches. Before #534: the width 128, 3 steps, 4 rows (values: 6, run C: 64), 64 patches and blocks of
1 to 8 patches for the Timestral backbone, and heads of 3 steps on 4 rows.

The numbers come from the code of the base commit of #534 (87d62f02) at these sizes, with the settings of this file
(proofs/numbers/gen_numbers.py of #534). Before #534, they came from the code of the paper runs at the old sizes (the
parity tool of #497 showed that this code gives them bit for bit), and from the code of #513, e2c14843 and f2c21236 for
the Timestral backbone.

The settings of this file. The stream reads 64 windows before its first batch (data.SHUFFLE_WINDOWS, not 4,096). A
direct call replaces the gradient checkpoint of model.py and loss.py. On the CPU with 1 thread, the recompute of a
checkpoint gives the same values: with and without the direct call, the losses CSV of each recipe is the same text, and
each tensor of the save and of the AdamW state is equal (proofs/numbers/proof_direct_call.py). The cases of CHECKPOINT
keep the checkpoint of torch. Its recompute stops early by an exception, and coverage counts that exit in model.py (the
GRU) and in timestral_blocks.py.

The checks. The columns and the row count must be equal, and each value within a relative 5e-5. Another CPU kernel sums
in another order: the ATen kernels with no vector instructions (ATEN_CPU_CAPABILITY=default) move each number by 3.4e-6
or less (#534). Two runs with the same kernels give the same text. Each l_*, val_err* and sigreg* value of each step is
not 0. A warmup of 1 step and an EMA momentum of 0.9 let the optimizer step, the weight decay and the teacher update
move the numbers of step 2 (in the warmup of 10,000 steps, a change of the weight decay moves no bit). The recipe values
has no warmup and the rate 2e-3: thus its cosine decay gives the rate 1e-3 at step 1 (the middle of the cosine) and 0 at
step 2, and step 2 reads the shape of the cosine. The numbers of 2 steps read only the first AdamW update: the 3 steps
of run C read the second one (beta2, the linear decay).

- With no teacher update, a number of step 2 of each latent recipe moves by 4.5e-4 or more (timestral_align is the
  smallest). The EMA momentum of run C (0.99995, then a ramp to 1) moves its teacher very little.
- With no optimizer step, a number of each recipe moves by 4.6e-2 or more.
- With no weight decay, the weakest change that #497 measured, a number of each recipe moves by 7.9e-5 or more (before
  #534: 1.7e-4).

The tests run on the CPU: on a GPU, the last bits of a value change with the model of the GPU.

The rows. In each latent recipe of our backbone, the seed gives a target to each window of each step, with one exception
in additions. The recipe align has 2 rows: at step 2, its mixup blends each row with the other row. A mixup partner that
is always row 0, or the row itself, moves its numbers. The recipe contrastive has 2 rows: thus the series family and the
rows family of the contrastive loss read another row. The recipe additions has 2 rows of 2 channels: its rows family
reads the other row in each channel. At step 2, one of its rows is a short series, and the mixup blends it with the
other row: 3 of the 4 windows have a target. The recipes of our backbone have no crossfade row: the digests of
tests/test_covariates.py check the crossfade rows and the triplets of the rules before #518 bit for bit. The Timestral
recipes have 4 to 12 rows. Each has 2 rows or more with targets at each step, a short series at 1 step or more and a
mixup at 1 step or more. The recipe values has 1 real row and 1 forked ARMA row. At step 2, its real row is a short
series, and the mixup blends it with the ARMA row. The mix of values is the paper mix with no triplet: it gives an odd
count of ARMA rows, which the timestral mix can not give. tests/test_covariates.py checks the batches of --mix paper
with a triplet bit for bit (a digest). The recipe timestral_contrastive has a pair of ARMA rows. In its 2 steps, a
composite row with no part takes an ARMA series, and another a free wave (the 2 branches of data.composite_row).

The corpus of tests/data has 2 small sources in the layout of GiftEvalPretrain: 3 hourly series, and 3 yearly series
that are shorter than 2 patches, thus they have no target with the rules before #518. In the index, the hourly source
has 2 times the weight of the yearly source. The corpus and its index come from the old code, which these tests can not
run again. Its last commit on the branch experiments is ea755fc5.

The B4 score: score.py reads the 2 sources of the corpus as 2 configurations of GIFT-Eval. m4_hourly has 3 windows of
1,452 values and a forecast of 48 values (3 patches). m4_yearly has 3 windows of 6 to 25 values, thus left padding, and
a forecast of 6 values. The score of each head reads the training window of its backbone, the default of score.py: 1,024
values (64 patches), as before #534. The yearly values are near 5,000: one float32 step of a forecast value moves
MAE[0.5] of m4_yearly by about 2e-5 of its value.

The heads. The heads of the paper read the model of the align case, and train 2 steps on 2 rows (with 1 row, the count
of the rows of the stream would not show a wrong step of the count). The attention head is in the group of align. The
linear head and the resblock head are in groups of their own: the worker of each of these groups trains the align case
again (with 1 worker, the module fixture trains it one time). The head of the Timestral backbone reads the model of
timestral_align.

The Timestral backbone with the query tokens (#513) has no paper run. The student of timestral_contrastive drops keys
(--dropkey 0.7): thus at step 1 its latents are not those of its teacher, and gap_latent is a real number. Without
DropKey, gap_latent of step 1 is the rounding of 1 - cos(h, h) (about 1e-8). ATEN_CPU_CAPABILITY=default then moves it
by 18 % (the old stored number: by 60 %, thus the old test failed with these kernels).

The Timestral backbone has the latent sphere by default after the code e2c14843. The recipes with --latent-sphere false
have the backbone before. The recipe timestral_run_c has the FLAGS of run C of #513 with a window of 256 values, the
width 64, 12 rows (10 real, 1 composite and 1 crossfade row, before #534: 64 rows), 3 steps and the rate 3e-2 (run C:
1e-3). With the ratios of run C, a batch of less than 33 rows has no ARMA row. The recipe timestral_run_c_sphere is the
same recipe with the sphere. At init, the RMSNorm before the sphere gives the norm sqrt(width), thus the sphere changes
no number of step 1. The rate 3e-2 moves the RMSNorm scales from 1 in the steps 1 and 2 (the linear decay gives the rate
0 at step 3). Then the sphere moves 7 numbers by more than the tolerance (sigreg_h of step 2: 3.1e-3). With 2 steps, the
sphere moves no number by more than 4.8e-6.
"""
import contextlib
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
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
NUMBERS = json.loads((DATA / "numbers.json").read_text())
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
SHUFFLE = 64   # the windows of the shuffle buffer of the stream (data.SHUFFLE_WINDOWS: 4,096)
SMALL = ["--warmup", "1", "--encoder-layers", "1", "--device", "cpu", "--log-every", "1", "--save-every", "1000",
         "--save-at", "", "--run-name", "t"] + CORPUS
OURS = ["--steps", "2", "--width", "32", "--forecaster-layers", "2"]   # the heads of our backbone: 8 of 4 values
EMA = ["--ema-tau", "0.9"]   # the latent losses: the teacher moves in 2 steps (0.95, then 1)
# The defaults of the code of the paper runs. --mix paper sets them. The other recipes of our backbone give them.
OLD_DEFAULTS = ["--dropkey", "0.7", "--time-scale-embedding", "learned"]
NO_SPHERE = ["--latent-sphere", "false"]   # the Timestral backbone before the sphere was its default
SPHERE = ["--latent-sphere", "true"]   # the default of --arch timestral from the code f2c21236
TIMESTRAL = ["--arch", "timestral", "--query-tokens", "--steps", "2", "--width", "64", "--forecaster-layers", "2",
             "--window", "256"]
# 4 rows: 2 real rows, 1 composite row and 1 crossfade row
ROWS = ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25"]
# The FLAGS of run C (window 32,768, width 256, 64 rows), with a window of 256 values (16 patches), the width 64 and 12
# rows: 10 real rows, 1 composite row and 1 crossfade row. The rate 3e-2 (run C: 1e-3) moves the RMSNorm scales before
# the sphere, thus the sphere moves the numbers (test_sphere_moves_run_c).
RUN_C = ["--arch", "timestral", "--query-tokens", "--covariates", "--rep-weight", "0", "--ema-schedule", "ramp",
         "--schedule", "linear", "--heads", "8", "--late-queries", "off", "--window", "256", "--batch-size", "12",
         "--arma-ratio", "0.03125", "--composite-ratio", "0.0625", "--crossfade-ratio", "0.078125", "--lr", "3e-2",
         "--steps", "3", "--width", "64", "--forecaster-layers", "2", "--seed", "2"]
RECIPES = {"align": ["--seed", "26", "--batch-size", "2", "--mix", "real"] + OURS + EMA + OLD_DEFAULTS,
           "contrastive": ["--loss", "contrastive", "--seed", "3", "--batch-size", "2", "--mix", "real"] + OURS + EMA
           + OLD_DEFAULTS,
           # the paper mix with no triplet: 1 real row and 1 forked ARMA row. No warmup: the cosine decay gives the
           # rate 1e-3 at step 1 (lr/2), thus step 2 reads the shape of the cosine.
           "values": ["--loss", "values", "--horizons", "2", "--mix", "paper", "--triplets", "0", "--arma-ratio", "0.5",
                      "--batch-size", "2", "--seed", "0", "--warmup", "0", "--lr", "2e-3"] + OURS,
           # 2 rows of 2 channels, and 1 forecaster layer for the 7 rolled copies
           "additions": ["--loss", "contrastive", "--channels", "2", "--horizons", "8", "--horizon-weights", "halving",
                         "--align-weight", "5", "--seed", "3", "--batch-size", "2", "--mix", "real", "--steps", "2",
                         "--width", "32", "--forecaster-layers", "1"] + EMA + OLD_DEFAULTS,
           # the window of the base (1,024 values, blocks of 1 to 8 patches): the B4 score of its head reads it
           "timestral_align": TIMESTRAL + ["--seed", "13", "--window", "1024"] + ROWS + EMA + NO_SPHERE,
           # 2 real rows, 2 forked ARMA rows, 3 composite rows and 1 crossfade row. The student drops keys. The
           # forecast blocks have 1 to 8 patches, as the default at 1,024 values.
           "timestral_contrastive": TIMESTRAL + ["--loss", "contrastive", "--seed", "4", "--batch-size", "8",
                                                 "--arma-ratio", "0.25", "--composite-ratio", "0.375",
                                                 "--crossfade-ratio", "0.125", "--dropkey", "0.7",
                                                 "--forecast-block", "8"] + EMA + NO_SPHERE,
           "timestral_run_c": RUN_C + NO_SPHERE, "timestral_run_c_sphere": RUN_C + SPHERE}
CHECKPOINT = {"contrastive", "timestral_align"}   # the recipes that keep the gradient checkpoint of torch
HEAD = ["--steps", "2", "--batch-size", "2", "--device", "cpu", "--run-name", "h"] + CORPUS
# The heads: (the backbone case, the head). The heads of the paper read the model of the align case.
HEADS = {**{head: ("align", head) for head in train_head.HEADS}, "timestral_resblock": ("timestral_align", "resblock")}
# The group of the tests of each head: the workers of the groups linear and resblock train the align case again.
GROUP = {"attention": "align", "linear": "linear", "resblock": "resblock", "timestral_resblock": "timestral_align"}


def direct(function, *args, use_reentrant=None, **kwargs):
    """The function of a gradient checkpoint with no checkpoint: no second forward, and the same values on the CPU."""
    return function(*args, **kwargs)


@contextlib.contextmanager
def settings(direct_call):
    """The settings of a training of this file: the small shuffle buffer, and with ``direct_call`` the direct call in
    place of the checkpoint of model.py and loss.py. The code of the other test files keeps its own settings."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        if direct_call:
            mp.setattr(M, "checkpoint", direct)
            mp.setattr(L, "checkpoint", direct)
        yield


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
    with settings(case not in CHECKPOINT):
        if case in RECIPES:
            train.main(SMALL + RECIPES[case] + ["--save-dir", str(path)])   # a flag of a recipe wins over SMALL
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
    """trained(case): the folder of the steps of a case: a recipe, or a head on the model of its backbone case. Each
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
