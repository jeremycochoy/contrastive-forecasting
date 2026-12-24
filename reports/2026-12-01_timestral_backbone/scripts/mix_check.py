"""The data of the default --mix timestral against the composite recipe of jeremycochoy/timestral-reproduction:
--composite-frac 0.1 --crossfade-frac 0.1 --mixup-p 0.3 (80 % real rows, 10 % composite rows, 10 % crossfade rows, and
the mixup on 30 % of the steps).

    PY=/home/jupyter/rnd_runs/timestral-reproduction-1/code_19d6b17/.venv/bin/python   # timestral at a534bdbd
    git -C /home/jupyter/timestral-reproduction archive 7b6bfa2 timestral_repro | tar -x -C /tmp/timestral_7b6bfa2
    $PY reports/2026-12-01_timestral_backbone/scripts/mix_check.py --timestral-repro /tmp/timestral_7b6bfa2

The script compares the rows of a step at batch 256, then one full step with the same real rows and the same generator
(the composite rows and the crossfade rows, value for value), then the mixup with the same weight and the same
permutation.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


def real_rows(n, seed=0):
    """(x [n, 1024, 1], observed): random walks, with left zero padding in each fourth row."""
    g = torch.Generator().manual_seed(seed)
    x = 100.0 + torch.cumsum(torch.randn(n, 1024, 1, generator=g), dim=1)
    for row in range(0, n, 4):
        x[row, :int(torch.randint(1, 900, (), generator=g))] = 0.0
    t = torch.arange(1024).view(1, -1, 1)
    first = (x != 0).float().argmax(dim=1, keepdim=True)
    return x, t >= first


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--timestral-repro", required=True, help="a folder that holds timestral_repro at 7b6bfa2")
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), args.timestral_repro]
    os.chdir(ROOT)
    import data
    import model as M
    import train
    from timestral_repro.data import MIXUP_ALPHA, FracMixLoader, mix_rows, mix_values

    ours = train.parse_args([])
    rows = data.step_rows(256, ours.mix, ours.arma_ratio, ours.composite_ratio, ours.crossfade_ratio, ours.triplets)
    theirs = mix_rows(256, 0.0, 0.1, 0.1)   # --arma-frac 0, --crossfade-frac 0.1, --composite-frac 0.1
    print(f"default of train.py: --mix {ours.mix}, --mixup-p {ours.mixup_p}, mixup Beta({train.MIXUP_ALPHA}, "
          f"{train.MIXUP_ALPHA}). Recipe: --mixup-p 0.3, Beta({MIXUP_ALPHA}, {MIXUP_ALPHA})")
    print(f"rows of a step at batch 256, ours:   real {rows['real']}, forked ARMA {rows['arma']}, composite "
          f"{rows['composite']}, crossfade {rows['cross']}")
    print(f"rows of a step at batch 256, recipe: real {theirs['real']}, forked ARMA {theirs['arma']}, composite "
          f"{theirs['composite']}, crossfade {theirs['crossfade']}")
    same_rows = (rows["real"], rows["arma"], rows["composite"], rows["cross"]) == (
        theirs["real"], theirs["arma"], theirs["composite"], theirs["crossfade"])
    same_mixup = ours.mixup_p == 0.3 and train.MIXUP_ALPHA == MIXUP_ALPHA

    x, observed = real_rows(rows["real"])
    zeros = torch.zeros(rows["real"], dtype=torch.int64)
    step = data.timestral_step((x, zeros, zeros), rows, np.random.default_rng(7))[0]
    loader = FracMixLoader([(x, observed, [None] * len(x))], theirs["arma"], theirs["composite"],
                           theirs["crossfade"], seed=7)
    recipe = next(iter(loader))[0]
    same_step = torch.equal(step, recipe)
    print(f"one step, the same real rows and the same generator: {len(step)} rows, the largest difference of a value "
          f"{(step - recipe).abs().max().item():.1e}, equal: {same_step}")

    a, perm = 0.37, torch.from_numpy(np.random.default_rng(8).permutation(256))
    mixed = M.zero_union_padding(a * step + (1 - a) * step[perm], step, step[perm])
    same_mix = torch.equal(mixed, mix_values(step, torch.ones_like(step, dtype=torch.bool), a, perm)[0])
    print(f"mixup with the same weight and permutation: equal: {same_mix}")
    ok = same_rows and same_mixup and same_step and same_mix
    print(f"the default --mix timestral is the composite recipe: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
