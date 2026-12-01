"""The speed of the training step of the default recipe on a GPU, against a stored bound.

The test stops only a large loss of speed: the bound is half the rate of the code of #497. The
exact check of a change is the comparison of 2 commits in turns (old, new, old, new) on the same
GPU. The bound is for one GPU model: on another model the test skips and gives its rate. Run it on
a GPU that no other job uses.
"""
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
# The median rate of the code of #497 in 3 turns against the old code, at batch 64 (the default
# recipe, the local corpus): 2.01 steps/s on 2026-12-01, an RTX 4090 of elisa with a job of another
# session on it, a CPU load of 46 to 50 on 32 threads. The bound is half of it. The same run at a
# CPU load of 2 to 4 gives 5.26 steps/s: the load of the machine moves the rate.
GPU, MIN_STEPS_PER_S = "NVIDIA GeForce RTX 4090", 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_speed(tmp_path, capsys):
    train.main(["--steps", "60", "--batch-size", "64", "--log-every", "20", "--save-every", "1000",
                "--save-at", "", "--save-dir", str(tmp_path), "--run-name", "t",
                "--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")])
    rate = float(re.findall(r"([\d.]+) steps/s", capsys.readouterr().out)[-1])
    if torch.cuda.get_device_name() != GPU:
        pytest.skip(f"the bound is for {GPU}: this {torch.cuda.get_device_name()} gives {rate:.2f} steps/s")
    assert rate >= MIN_STEPS_PER_S
