"""The numbers of 3 training steps of a small model, for each loss, against stored numbers.

The stored numbers come from the code of the paper runs: the parity tool of #497 showed that this
code gives them bit for bit. A change of a value of the training changes them. One CPU thread keeps
the sums in one order. The corpus of tests/data has 2 small sources in the layout of
GiftEvalPretrain.
"""
import csv
import json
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
         "--data-index", str(DATA / "index.json.gz")]
RECIPES = {"align": [], "contrastive": ["--loss", "contrastive"],
           "values": ["--loss", "values", "--mix", "paper", "--arma-ratio", "0.25"]}


@pytest.mark.parametrize("recipe", RECIPES)
def test_numbers(recipe, tmp_path):
    torch.set_num_threads(1)
    train.main(RECIPES[recipe] + SMALL + ["--save-dir", str(tmp_path)])
    with open(tmp_path / "t_losses.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows == json.loads((DATA / "numbers.json").read_text())[recipe]
