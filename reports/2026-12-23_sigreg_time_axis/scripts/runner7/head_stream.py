"""cf#528 λ=1/10 (runner7): the Hub stream of a code tree with the data arguments of a head of the run, on the CPU. A head
(follow_heads.sh: train_head.py --backbone <save> --head resblock --covariates --schedule linear --steps 15000) reads
data.real_draw_batches with 256 rows of 32,768 values a step (the head seed 20260722, the default index, no --data-root),
through data.prefetch(..., 8), as train_head.py does. The script gives the batches per second and the bytes per batch
after batch 10, and writes the sha256 of the first K batches (as stream_hash.py of the orchestrator, run6/).

With DEPTH (and THREADS), the stream gets the look-ahead of head_lookahead.py of cf-513s: DEPTH chunks in flight for each
large family, and THREADS read threads (default 32). The pools draw their chunks with their own generators in the order of
the reads, thus the batches stay the same: compare the hash files.
    python3 head_stream.py <code dir> <batches> <K> <hash file> [DEPTH [THREADS]]
"""
import hashlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

code_dir, n_batches, n_hashed, hash_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
depth = int(sys.argv[5]) if len(sys.argv) > 5 else 0
threads = int(sys.argv[6]) if len(sys.argv) > 6 else 32
sys.path.insert(0, code_dir)
import data  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

counts = {"bytes": 0, "reads": 0}
lock = threading.Lock()
original_fetch = data.fetch


def counting_fetch(*args, **kwargs):
    payload = original_fetch(*args, **kwargs)
    with lock:
        counts["bytes"] += len(payload)
        counts["reads"] += 1
    return payload


def digest(batch):
    h = hashlib.sha256()
    for part in batch:
        array = part.numpy() if isinstance(part, torch.Tensor) else np.asarray(part)
        h.update(str((array.dtype, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


data.fetch = counting_fetch
if depth:   # head_lookahead.py of cf-513s, deepen()
    class DeepPool(data.StreamingPool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pending.extend(self.submit() for _ in range(depth - 1))
    data.StreamingPool = DeepPool
    data.ThreadPoolExecutor = lambda _: ThreadPoolExecutor(threads)
print(f"head stream: 256 rows of 32768 values, seed 20260722, look-ahead "
      f"{f'{depth} chunks, {threads} threads' if depth else 'none (1 chunk, 8 threads)'}", flush=True)
start = time.time()
batches = data.prefetch(data.real_draw_batches(256, [20260722, 0], None, None, window=32768), 8)
marks, digests = [], []
for i in range(n_batches):
    batch = next(batches)
    if i < n_hashed:
        digests.append(digest(batch))
    marks.append((time.time(), counts["bytes"], counts["reads"]))
    if i in (0, 9) or (i + 1) % 20 == 0:
        print(f"batch {i + 1}: {marks[-1][0] - start:7.1f} s, {counts['bytes'] / 1e9:6.2f} GB in {counts['reads']} reads",
              flush=True)
with open(hash_file, "w") as f:
    f.write("\n".join(digests) + "\n")
first, last = marks[min(9, len(marks) - 1)], marks[-1]
span, n = last[0] - first[0], len(marks) - 10
print(f"after batch 10: {n / span:.2f} batches/s, {(last[1] - first[1]) / n / 1e6:.1f} MB per batch, "
      f"{(last[1] - first[1]) / span / 1e6:.1f} MB/s, {(last[2] - first[2]) / n:.1f} reads per batch", flush=True)
