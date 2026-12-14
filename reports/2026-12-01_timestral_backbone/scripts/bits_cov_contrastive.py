"""The 2 anchor masks of the contrastive loss with --covariates (cf#513, PR #518) keep the numbers of a run with no
covariates bit for bit. This script compares the code of a revision before the masks (--old, 8acdbf9e) with the code
of this checkout, on the CPU with the GPU hidden:

1. Random batches with no forecast only in the padding (the query tokens with no covariates): the losses, the parts of
   the losses CSV and the gradients of loss.contrastive_losses and loss.positive_parts, with torch.equal.
2. 3 training steps of train.py on the corpus of tests/data, for 4 cases: the losses CSV as text, and each tensor of
   the final save with torch.equal.

Run from the root of the checkout:

    CUDA_VISIBLE_DEVICES= python3 reports/2026-12-01_timestral_backbone/scripts/bits_cov_contrastive.py
"""
import argparse
import importlib.util
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

NEW = Path.cwd()
MODULES = ("loss.py", "train.py", "data.py", "model.py", "kernels.py", "timestral_blocks.py")
CORPUS = ["--data-root", str(NEW / "tests/data/corpus"), "--data-index", str(NEW / "tests/data/index.json.gz")]
SMALL = ["--steps", "3", "--seed", "2", "--width", "128", "--encoder-layers", "1", "--forecaster-layers", "2",
         "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t",
         "--warmup", "1"] + CORPUS
ROWS = ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--ema-tau", "0.9"]
TIMESTRAL = ["--arch", "timestral", "--query-tokens", "--loss", "contrastive"] + ROWS
TARGET = ["--forecast-negatives", "matched", "--tau", "2.5", "--contrastive-weight", "20", "--sigreg-e", "0.025",
          "--sigreg-h", "0.25"]
CASES = {"timestral_contrastive of test_numbers": TIMESTRAL,
         "matched, no representation pair, tau 2.5, weight 20": TIMESTRAL + TARGET + ["--representation-pair", "false"],
         "matched, representation pair, tau 2.5, weight 20": TIMESTRAL + TARGET,
         "our forecaster, contrastive of test_numbers": ["--loss", "contrastive", "--dropkey", "0.7",
                                                         "--time-scale-embedding", "learned"] + ROWS}
STEP = ("import sys, torch; sys.path.insert(0, sys.argv[1]); torch.set_num_threads(1); import train; "
        "train.main(sys.argv[2:])")


def export(revision, folder):
    """The modules of the code of ``revision`` in ``folder``."""
    for name in MODULES:
        (folder / name).write_bytes(subprocess.run(["git", "show", f"{revision}:{name}"], check=True,
                                                   capture_output=True).stdout)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    sys.path.pop(0)
    return module


def random_case(seed, B=4, T=9, C=2, H=8):
    """Random latents with left padding and a padding row. No forecast: the padding and the last patch."""
    g = torch.Generator().manual_seed(seed)
    f, h, teacher, f1 = (torch.randn(B, T, C, H, generator=g) for _ in range(4))
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :3], pad[2, :1, 1], pad[3] = True, True, True
    no_forecast = pad.clone()
    no_forecast[:, -1] = True
    return f, h, teacher, f1, pad, no_forecast


def fraction(L, f, h, teacher, f1, pad, no_forecast, rollout, rep_pair, matched, tau):
    """The losses, the 2 dicts of the CSV parts and the gradients of one case."""
    f, h, f1 = (x.clone().requires_grad_(True) for x in (f, h, f1))
    roll, nf = ([f1], None) if rollout else ([], no_forecast)
    losses, floor = L.contrastive_losses(f, h, teacher, roll, pad, tau, L.NEGATIVES, nf, rep_pair, return_floor=True,
                                         matched=matched)
    return losses, floor, L.positive_parts(f, h, teacher, pad, tau, nf, rep_pair), torch.autograd.grad(
        sum(losses), [f, h] + roll)


def same(a, b):
    if isinstance(a, dict):
        return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def check_random(old, new):
    grid = list(itertools.product(range(5), [False, True], [True, False], [False, True], [0.3, 0.7, 2.5]))
    equal = sum(all(same(a, b) for a, b in zip(fraction(old, *random_case(seed), *flags),
                                               fraction(new, *random_case(seed), *flags)))
                for seed, *flags in grid)
    print(f"random batches: {equal} of {len(grid)} cases bit for bit", flush=True)
    return len(grid) - equal


def check_training(old_folder, out):
    """The count of the cases whose losses CSV or final weights differ."""
    env, failures = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}, 0
    for i, (name, flags) in enumerate(CASES.items()):
        saves = {}
        for tag, code in (("old", old_folder), ("new", NEW)):
            saves[tag] = out / f"{i}_{tag}"
            saves[tag].mkdir()
            subprocess.run([sys.executable, "-c", STEP, str(code)] + flags + SMALL + ["--save-dir", str(saves[tag])],
                           check=True, cwd=code, capture_output=True, env=env)
        csv = [(saves[t] / "t_losses.csv").read_text() for t in ("old", "new")]
        weights = [torch.load(saves[t] / "t_final.pth", map_location="cpu") for t in ("old", "new")]
        same_csv, same_weights = csv[0] == csv[1], same(*weights)
        failures += (not same_csv) + (not same_weights)
        print(f"{name}: losses CSV {'same' if same_csv else 'DIFFERENT'}, final weights "
              f"{'same' if same_weights else 'DIFFERENT'}", flush=True)
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--old", default="8acdbf9e", help="the revision before the 2 anchor masks")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        old_folder = Path(tmp) / "old"
        old_folder.mkdir()
        export(args.old, old_folder)
        failures = check_random(load(old_folder / "loss.py", "old_loss"), load(NEW / "loss.py", "new_loss"))
        failures += check_training(old_folder, Path(tmp))
    if failures:   # a mismatch fails the check (the audit of Sol)
        sys.exit(f"{failures} mismatches: the anchor masks change the numbers of a run with no covariates")


if __name__ == "__main__":
    main()
