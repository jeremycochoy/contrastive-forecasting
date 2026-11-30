"""The numbers of 3 training steps of a small model, for each loss and for the additions together
(2 channels, 8 horizons at the weights 1/2^i, L_align on the contrastive loss), against stored numbers.

The stored numbers come from the code of the paper runs: the parity tool of #497 showed that this
code gives them bit for bit. A warmup of 1 step and an EMA momentum of 0.9 let the optimizer step,
the weight decay and the teacher update move the values (in the warmup of 10,000 steps a change
of the weight decay moves no bit). The columns and the row count must be equal, and each value
within a relative 5e-5: another CPU kernel sums in another order (up to 3.3e-6). The weakest
change of the training that #497 measured, no weight decay, moves a value by 1.8e-4. The corpus
of tests/data has 2 small sources in the layout of GiftEvalPretrain. The corpus, its index and the
numbers come from the code at e75fc994 (the old code), which these tests can not run again.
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
import train  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
SMALL = ["--steps", "3", "--batch-size", "8", "--width", "128", "--encoder-layers", "1",
         "--forecaster-layers", "2", "--device", "cpu", "--log-every", "1", "--save-every", "1000",
         "--save-at", "", "--run-name", "t", "--data-root", str(DATA / "corpus"),
         "--data-index", str(DATA / "index.json.gz"), "--warmup", "1"]
EMA = ["--ema-tau", "0.9"]  # the latent losses: the teacher moves in 3 steps
RECIPES = {"align": EMA, "contrastive": ["--loss", "contrastive"] + EMA,
           "values": ["--loss", "values", "--mix", "paper", "--arma-ratio", "0.25"],
           "additions": ["--loss", "contrastive", "--channels", "2", "--horizons", "8",
                         "--horizon-weights", "halving", "--align-weight", "5"] + EMA}


def close(a, b):
    try:
        return math.isclose(float(a), float(b), rel_tol=5e-5)
    except ValueError:
        return a == b


@pytest.mark.parametrize("recipe", RECIPES)
def test_numbers(recipe, tmp_path):
    torch.set_num_threads(1)
    train.main(RECIPES[recipe] + SMALL + ["--save-dir", str(tmp_path)])
    with open(tmp_path / "t_losses.csv") as f:
        rows = list(csv.DictReader(f))
    expected = json.loads((DATA / "numbers.json").read_text())[recipe]
    assert [list(r) for r in rows] == [list(r) for r in expected]
    assert all(close(r[k], e[k]) for r, e in zip(rows, expected) for k in e)
