"""The first batches of the head stream, with and without head_lookahead.py: the md5 of each batch and the rate (cf#513).

  python3 head_lookahead_check.py <code folder> <window> <batches> {plain,deep} > <file>
The md5 lines of the 2 modes must be equal. The last line gives the rate after the first 10 batches.
"""
import hashlib
import os
import sys
import time

code, window, count, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, os.path.abspath(code))
import data  # noqa: E402  (the module of the code folder)

if mode == "deep":
    from head_lookahead import deepen
    deepen(data)
HEAD_SEED = 20260722   # the default seed of train_head.py
batches = data.prefetch(data.real_batches(256, [HEAD_SEED, 0], None, None, window=window), 8)
start = None
for i in range(count):
    batch = next(batches)
    print(i, hashlib.md5(b"".join(t.numpy().tobytes() for t in batch)).hexdigest(), flush=True)
    if i == 9:
        start = time.time()
print(f"rate: {(count - 10) / (time.time() - start):.2f} batches/s ({mode})", file=sys.stderr)
