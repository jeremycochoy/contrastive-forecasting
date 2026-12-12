"""The synthetic rows of a run on synthetic rows only against the run synthetic8h_const of
jeremycochoy/timestral-reproduction (#513): --arma-frac 0.015625 --composite-frac 0.4921875 --crossfade-frac 0.4921875
--mixup-p 0.3, 256 rows of 8,192 values, seed 0. The run started on the code of c444d80.

    PY=/home/jupyter/rnd_runs/timestral-reproduction-1/code_19d6b17/.venv/bin/python   # it has the timestral package
    git -C /home/jupyter/timestral-reproduction archive c444d80 timestral_repro | tar -x -C /tmp/timestral_c444d80
    $PY reports/2026-12-01_timestral_backbone/scripts/synth_only_check.py --timestral-repro /tmp/timestral_c444d80

The script compares the rows of a step, then the values of the first batches at the same seed (the forked ARMA rows,
the composite rows and the crossfade rows), then the mixup with the same weight and the same permutation. It prints
the digests that tests/test_synthetic_only.py keeps.
"""
import argparse
import hashlib
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TARGET = dict(mix="timestral", arma_ratio=0.015625, composite_ratio=0.4921875, crossfade_ratio=0.4921875, triplets=0)
SMALL = dict(TARGET, arma_ratio=0.125, composite_ratio=0.4375, crossfade_ratio=0.4375)


def digest(tensors):
    """The first 16 hex digits of the SHA-256 of the bytes of the tensors (tests/test_synthetic_only.py)."""
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--timestral-repro", required=True, help="a folder that holds timestral_repro at c444d80")
    p.add_argument("--steps", type=int, default=3, help="the batches to compare at 8,192 values")
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), args.timestral_repro]
    os.chdir(ROOT)
    import data
    import model as M
    import train
    from timestral_repro.data import MIXUP_ALPHA, FracMixLoader, mix_rows, mix_values, no_stream_rows

    ok = True
    for batch_size, window, shares, steps in ((16, 256, SMALL, 2), (256, 8192, TARGET, args.steps)):
        rows = data.step_rows(batch_size, **shares)
        theirs = mix_rows(batch_size, shares["arma_ratio"], shares["crossfade_ratio"], shares["composite_ratio"])
        same_rows = (rows["real"], rows["arma"], rows["composite"], rows["cross"]) == (
            theirs["real"], theirs["arma"], theirs["composite"], theirs["crossfade"])
        loader = FracMixLoader(no_stream_rows(window), theirs["arma"], theirs["composite"], theirs["crossfade"],
                               seed=0 + 10_000)
        recipe = [x for x, _, _ in itertools.islice(iter(loader), steps)]
        ours = [x for x, _, _ in itertools.islice(data.batches(batch_size, **shares, seed=0, window=window), steps)]
        same = all(torch.equal(a, b) for a, b in zip(ours, recipe))
        gap = max((a - b).abs().max().item() for a, b in zip(ours, recipe))
        # Timestral marks each synthetic value as observed. Our model reads the left zeros as padding: none here.
        unpadded = all(bool((x[:, 0] != 0).all()) for x in ours)
        print(f"{batch_size} rows of {window} values: ours {rows}, Timestral {theirs}. The first {steps} batches at "
              f"seed 0: the largest difference of a value {gap:.1e}, equal: {same}, no left padding: {unpadded}. "
              f"Digests of the first 2: ours {digest(ours[:2])}, Timestral {digest(recipe[:2])}")
        ok = ok and same_rows and same and unpadded

    step = ours[0]
    a, perm = 0.37, torch.from_numpy(np.random.default_rng(8).permutation(len(step)))
    mixed = M.zero_union_padding(a * step + (1 - a) * step[perm], step, step[perm])
    same_mix = torch.equal(mixed, mix_values(step, torch.ones_like(step, dtype=torch.bool), a, perm)[0])
    defaults = train.parse_args([])
    same_mixup = defaults.mixup_p == 0.3 and train.MIXUP_ALPHA == MIXUP_ALPHA
    print(f"mixup with the same weight and permutation: equal: {same_mix}. --mixup-p {defaults.mixup_p}, Beta"
          f"({train.MIXUP_ALPHA}, {train.MIXUP_ALPHA}). Timestral: --mixup-p 0.3, Beta({MIXUP_ALPHA}, {MIXUP_ALPHA})")
    ok = ok and same_mix and same_mixup
    print(f"the synthetic rows of our timestral mix are those of synthetic8h_const: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
