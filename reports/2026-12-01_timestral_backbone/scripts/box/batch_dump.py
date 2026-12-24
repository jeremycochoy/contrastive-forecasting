"""Save the first N batches of the data path of the second stage of cf#513 (the stream of stage2_data_rate.py: the
command of README.md "A second stage from a save", seed 1, position 0) to an .npz file, with the md5 of each batch. Two
boxes give 2 files. batch_compare.py finds the rows that differ.
    python3 batch_dump.py <code folder> --data-root <folder> --batches 3 --out <file.npz>
"""
import argparse
import hashlib
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("--data-root")
p.add_argument("--batches", type=int, default=3)
p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
import data  # noqa: E402

shares = dict(mix="timestral", arma_ratio=0.0303, composite_ratio=0.0758, crossfade_ratio=0.0909, triplets=0)
print("rows of a step:", data.step_rows(256, **shares), flush=True)
stream = data.batches(256, **shares, seed=1, position=0, root=a.data_root, window=8192, covariates=True)
arrays = {}
for i in range(a.batches):
    batch = next(stream)
    print(i, hashlib.md5(b"".join(x.numpy().tobytes() for x in batch)).hexdigest(), flush=True)
    for j, x in enumerate(batch):
        arrays[f"b{i}_{j}"] = x.numpy()
np.savez(a.out, **arrays)
print("saved", a.out, flush=True)
os._exit(0)
