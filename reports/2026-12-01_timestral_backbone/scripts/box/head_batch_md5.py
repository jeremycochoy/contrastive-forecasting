"""The md5 of the first N batches of the head stream of train_head.py --covariates (data.real_draw_batches, batch 256,
seed 20260722, window 8,192), from the Hub and from a local copy (--data-root). Equal md5s: a head may read the local
copy and see the batches of a head that reads the Hub.
    python3 head_batch_md5.py <code folder> [--data-root <folder>] [--batches 3]
"""
import argparse
import hashlib
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("--data-root")
p.add_argument("--batches", type=int, default=3)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
import data  # noqa: E402

start = time.time()
stream = data.real_draw_batches(256, [20260722, 0], None, a.data_root, window=8192)
for i in range(a.batches):
    batch = next(stream)
    arrays = batch if isinstance(batch, (tuple, list)) else (batch,)
    print(i, hashlib.md5(b"".join(x.numpy().tobytes() for x in arrays)).hexdigest(),
          [tuple(x.shape) for x in arrays], f"{time.time() - start:.1f} s", flush=True)
print("source:", a.data_root or "the Hub stream", flush=True)
os._exit(0)
