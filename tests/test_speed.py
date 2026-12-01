"""The speed of the training step of the default model on a GPU, against a stored bound.

The test stops only a large loss of speed. At 8 rows, most of the time of a step is its fixed cost:
the calls of the model, of the loss and of the stream. Thus one bound holds on each recent GPU. The
exact check of a change is the comparison of 2 commits in turns (old, new, old, new) on the same
GPU, at the batch of the run. The test takes about 1,400 MiB of GPU memory for 3 s.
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
# The code of #497 gives 5.6 to 6.5 steps/s on an RTX 4090 of elisa (2026-12-01, 5 runs, a job of
# another session on the GPU, a CPU load of 8 to 12 on 32 threads). The bound leaves room for a slower
# GPU and for a machine with more load.
MIN_STEPS_PER_S = 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_speed(tmp_path, capsys):
    train.main(["--steps", "10", "--batch-size", "8", "--log-every", "5", "--save-every", "1000",
                "--save-at", "", "--save-dir", str(tmp_path), "--run-name", "t",
                "--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")])
    # The last rate is that of the steps 6 to 10: step 1 holds the start of CUDA.
    rate = float(re.findall(r"([\d.]+) steps/s", capsys.readouterr().out)[-1])
    assert rate >= MIN_STEPS_PER_S
