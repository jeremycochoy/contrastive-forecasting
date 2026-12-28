"""The Hub stream of a code tree with the data arguments of the λ=1/10 run: the sha256 of the first K batches, and the
batches per second and the bytes per batch after batch 10.

    python3 stream_hash.py <code dir> <batches> <K> <hash file>
"""
import hashlib
import sys
import threading
import time

code_dir, n_batches, n_hashed, hash_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, code_dir)
import data  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train  # noqa: E402

FLAGS = ("--arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 "
         "--sigreg-residual 1 --align-weight 2.25 --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 "
         "--composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 "
         "--warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 "
         "--forecast-block 64 --late-queries off --latent-sphere true --run-name stream_test").split()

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
args = train.parse_args(FLAGS)
assert args.data_root is None
shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
              crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
start = time.time()
batches = data.batches(args.batch_size, **shares, seed=args.seed, position=0, index=args.data_index, root=None,
                       channels=args.channels, window=args.window, covariates=args.covariates, missing=args.missing)
marks, digests = [], []
for i in range(n_batches):
    batch = next(batches)
    if i < n_hashed:
        digests.append(digest(batch))
    marks.append((time.time(), counts["bytes"], counts["reads"]))
    if i in (0, 9) or (i + 1) % 50 == 0:
        print(f"batch {i + 1}: {marks[-1][0] - start:7.1f} s, {counts['bytes'] / 1e9:6.2f} GB in {counts['reads']} reads",
              flush=True)
with open(hash_file, "w") as f:
    f.write("\n".join(digests) + "\n")
first, last = marks[min(9, len(marks) - 1)], marks[-1]
span, n = last[0] - first[0], len(marks) - 10
print(f"after batch 10: {n / span:.2f} batches/s, {(last[1] - first[1]) / n / 1e6:.1f} MB per batch, "
      f"{(last[1] - first[1]) / span / 1e6:.1f} MB/s, {len(data.CDN_ADDRESSES) if hasattr(data, 'CDN_ADDRESSES') else 0} "
      f"CDN addresses kept", flush=True)
