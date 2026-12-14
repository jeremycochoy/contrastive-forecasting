"""The rate of the data path of the second stage of cf#513, with no model step: the batches of train.py for the command of
README.md, "A second stage from a save" (real and synthetic rows, --covariates, window 8,192, batch 256, seed 1).

    python3 stage2_data_rate.py <code folder> [--data-root <folder>] [--batches 300] [--md5 0] [--lookahead 0]
--md5 N prints the md5 of the first N batches, to compare a local copy with the Hub stream. --lookahead D keeps D chunks
in flight for each large family (head_lookahead.py). The rate starts after the first batch. Exit code 0.
"""
import argparse
import hashlib
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("--data-root")
p.add_argument("--batches", type=int, default=300)
p.add_argument("--md5", type=int, default=0)
p.add_argument("--lookahead", type=int, default=0)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
import data  # noqa: E402  (the module of the code folder)

if a.lookahead:
    from head_lookahead import deepen
    deepen(data, depth=a.lookahead)
shares = dict(mix="timestral", arma_ratio=0.0303, composite_ratio=0.0758, crossfade_ratio=0.0909, triplets=0)
print("rows of a step:", data.step_rows(256, **shares), flush=True)
start = time.time()
stream = data.batches(256, **shares, seed=1, position=0, root=a.data_root, window=8192, covariates=True)
first, waits = None, []
for i in range(a.batches):
    t = time.time()
    batch = next(stream)
    if i < a.md5:
        print(i, hashlib.md5(b"".join(x.numpy().tobytes() for x in batch)).hexdigest(), flush=True)
    if first is None:
        first = time.time()
        print(f"first batch after {first - start:.1f} s; shapes {[tuple(x.shape) for x in batch]}", flush=True)
    else:
        waits.append(time.time() - t)
took = time.time() - first
waits.sort()
print(f"{len(waits)} batches in {took:.1f} s: {len(waits) / took:.2f} batches/s. Wait for a batch: median "
      f"{waits[len(waits) // 2]:.3f} s, 99 % {waits[int(len(waits) * 0.99)]:.3f} s, longest {waits[-1]:.2f} s "
      f"({a.data_root or 'the Hub stream'}, look-ahead {a.lookahead or 'as in the code'})", flush=True)
os._exit(0)   # the threads of the stream hold no file that needs a close
