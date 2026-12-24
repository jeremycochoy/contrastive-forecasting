"""Save the first batches of the head stream of train_head.py --covariates (data.real_draw_batches: batch 256, window
8,192, --seed 20260722, from row 0) in files of --per-file batches: batches_000.pt, batches_001.pt ... Each file is a
list of (x, frequency ids, seasonality ids, series ids, roles). head_run.py reads them in place of the stream: the step
times, the gates and the pair runs of the head speed round (cf#513) then read the same rows with no wait for data.
    HF_TOKEN=... python3 dump_batches.py <code folder> <out folder> --batches 2000 --per-file 50
"""
import argparse
import hashlib
import os
import sys
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("out")
p.add_argument("--batches", type=int, default=16)
p.add_argument("--per-file", type=int, default=8)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
import data  # noqa: E402

os.makedirs(a.out, exist_ok=True)
start, part = time.time(), []
stream = data.real_draw_batches(256, [20260722, 0], None, None, window=8192)
for i in range(a.batches):
    batch = next(stream)
    part.append(batch)
    digest = hashlib.md5(b"".join(t.numpy().tobytes() for t in batch)).hexdigest()
    print(i, digest, data.role_counts(batch[3], batch[4]), f"{time.time() - start:.1f} s", flush=True)
    if len(part) == a.per_file or i == a.batches - 1:
        path = os.path.join(a.out, f"batches_{i // a.per_file:03d}.pt")
        torch.save(part, path + ".tmp")
        os.replace(path + ".tmp", path)
        part = []
print(f"{a.batches} batches in {time.time() - start:.0f} s", flush=True)
os._exit(0)
