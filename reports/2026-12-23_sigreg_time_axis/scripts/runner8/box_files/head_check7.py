"""cf#528 λ=1/10 (runner7, plan C): the hash check of the head stream with the head_lookahead.py of the run folder (its deepen()
with its defaults: HEAD_LOOKAHEAD chunks, 32 threads, pieces of 1 MB), as follow_heads.sh runs it. head_stream.py of runner7
with the deepen() of that file in place of its own copy: the sha256 of the first K batches (256 rows of 32,768 values, the
head seed 20260722), to compare with head_hash_default.txt (the default stream on the same box).
    HEAD_LOOKAHEAD=4 python3 head_check7.py <code dir> <batches> <K> <hash file>     (head_lookahead.py in the folder of this file)
"""
import hashlib
import os
import sys
import time

code_dir, n_batches, n_hashed, hash_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, code_dir)
import data  # noqa: E402
import head_lookahead  # noqa: E402
import numpy as np  # noqa: E402
import requests.models  # noqa: E402
import torch  # noqa: E402


def digest(batch):
    h = hashlib.sha256()
    for part in batch:
        array = part.numpy() if isinstance(part, torch.Tensor) else np.asarray(part)
        h.update(str((array.dtype, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


head_lookahead.deepen(data)
print(f"head_check7: head_lookahead.py DEPTH {head_lookahead.DEPTH}, THREADS {head_lookahead.THREADS}, PIECE {head_lookahead.PIECE}; "
      f"requests.models.CONTENT_CHUNK_SIZE {requests.models.CONTENT_CHUNK_SIZE}", flush=True)
start = time.time()
batches = data.prefetch(data.real_draw_batches(256, [20260722, 0], None, None, window=32768), 8)
digests = []
for i in range(n_batches):
    batch = next(batches)
    if i < n_hashed:
        digests.append(digest(batch))
with open(hash_file, "w") as f:
    f.write("\n".join(digests) + "\n")
print(f"{n_batches} batches in {time.time() - start:.1f} s", flush=True)
