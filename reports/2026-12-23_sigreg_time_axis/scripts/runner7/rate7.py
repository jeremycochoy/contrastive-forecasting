"""cf#528 λ=1/10 (runner7): the rate of the Hub stream on chunks that no test read before (another seed), on the CPU. On cf-528j, a
second read of the same chunks was faster (the trainer stream with the default stream: 4.72 batches/s at the first read, 12.24 at
a later read of the same batches), thus a rate test reads new chunks: a seed that no other test used.
  trainer: data.batches with the data arguments of rsphere_lambda10.env (train.parse_args of its FLAGS), but --seed SEED.
  head:    data.real_draw_batches with 256 rows of 32,768 values (the head of follow_heads.sh), seed SEED, through prefetch(8).
With DEPTH > 0: the look-ahead of head_lookahead.py (deepen: DEPTH chunks in flight for each large family, THREADS threads).
With REQ_CHUNK=<bytes>: requests.models.CONTENT_CHUNK_SIZE (the piece of each read of a response body, default 10,240 bytes).
    python3 rate7.py <code dir> <trainer|head> <SEED> <batches> [DEPTH [THREADS]]
"""
import os
import sys
import threading
import time

code_dir, kind, seed, n_batches = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
depth = int(sys.argv[5]) if len(sys.argv) > 5 else 0
threads = int(sys.argv[6]) if len(sys.argv) > 6 else 32
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, code_dir)
import data  # noqa: E402

if depth:
    from head_lookahead import deepen  # noqa: E402
    deepen(data, depth, threads)
if os.environ.get("REQ_CHUNK"):   # requests reads a body (.content) in pieces of CONTENT_CHUNK_SIZE (10 KB). The bytes stay the same.
    import requests.models  # noqa: E402
    requests.models.CONTENT_CHUNK_SIZE = int(os.environ["REQ_CHUNK"])
counts = {"bytes": 0, "reads": 0}
lock = threading.Lock()
original_fetch = data.fetch


def counting_fetch(*args, **kwargs):
    payload = original_fetch(*args, **kwargs)
    with lock:
        counts["bytes"] += len(payload)
        counts["reads"] += 1
    return payload


data.fetch = counting_fetch
if kind == "trainer":
    import train  # noqa: E402
    FLAGS = ("--arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 "
             "--sigreg-residual 1 --align-weight 2.25 --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 "
             "--composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 "
             "--warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 "
             "--forecast-block 64 --late-queries off --latent-sphere true --run-name rate_test").split()
    args = train.parse_args(FLAGS)
    assert args.data_root is None
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    batches = data.batches(args.batch_size, **shares, seed=seed, position=0, index=args.data_index, root=None,
                           channels=args.channels, window=args.window, covariates=args.covariates, missing=args.missing)
else:
    batches = data.prefetch(data.real_draw_batches(256, [seed, 0], None, None, window=32768), 8)
print(f"rate7: {kind} stream, seed {seed}, look-ahead {f'{depth} chunks, {threads} threads' if depth else 'none'}, "
      f"requests piece {os.environ.get('REQ_CHUNK', '10240 (default)')} bytes", flush=True)
start = time.time()
marks = []
for i in range(n_batches):
    next(batches)
    marks.append((time.time(), counts["bytes"], counts["reads"]))
    if i in (0, 9) or (i + 1) % 50 == 0:
        print(f"batch {i + 1}: {marks[-1][0] - start:7.1f} s, {counts['bytes'] / 1e9:6.2f} GB in {counts['reads']} reads", flush=True)
first, last = marks[min(9, len(marks) - 1)], marks[-1]
span, n = last[0] - first[0], len(marks) - 10
print(f"RATE {kind} seed {seed} depth {depth}: after batch 10: {n / span:.2f} batches/s, {(last[1] - first[1]) / n / 1e6:.1f} MB "
      f"per batch, {(last[1] - first[1]) / span / 1e6:.1f} MB/s", flush=True)
