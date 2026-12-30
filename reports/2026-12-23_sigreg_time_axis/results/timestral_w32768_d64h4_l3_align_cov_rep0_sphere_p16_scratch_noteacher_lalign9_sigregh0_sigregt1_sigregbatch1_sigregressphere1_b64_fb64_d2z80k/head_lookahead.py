"""train_head.py with more Hub reads in flight, for a box with a slow read of each chunk (cf#513, cf-513s).

cf#528 λ=1/10 (runner7, cf-528j): head_lookahead.py of cf-513s (md5 282b0955) with one more setting in deepen(): requests reads
the body of each response in pieces of PIECE bytes (requests.models.CONTENT_CHUNK_SIZE: 10,240 bytes by default, here
HEAD_READ_PIECE, 1 MB by default). On cf-528j, the head stream with 4 chunks and 32 threads gave 2.90 batches/s with pieces of
10 KB and 3.88 with pieces of 1 MB (rate7.py, new chunks). The piece changes no byte of a response, thus no batch.
train_lookahead.py of the run folder imports deepen from this file, thus the trainer gets the same settings.

The stream of data.py keeps 1 chunk in flight for each large family, and 8 threads read. This file keeps DEPTH chunks in
flight, and THREADS threads read. A pool draws its chunks with its own generator in the order of the reads, so the
chunks, the windows and the batches stay the same (head_lookahead_check.py compares the batches bit for bit). The head
code of the run does not change: the first argument is its train_head.py, and that file gets the other arguments.
  python3 head_lookahead.py <code folder>/train_head.py --backbone <save> --head resblock
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

DEPTH = int(os.environ.get("HEAD_LOOKAHEAD", "4"))
THREADS = int(os.environ.get("HEAD_READ_THREADS", "32"))
PIECE = int(os.environ.get("HEAD_READ_PIECE", str(1 << 20)))


def deepen(data, depth=DEPTH, threads=THREADS, piece=PIECE):
    """Give the stream of the module `data` the look-ahead `depth`, `threads` read threads, and reads of `piece` bytes."""
    class DeepPool(data.StreamingPool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pending.extend(self.submit() for _ in range(depth - 1))

    data.StreamingPool = DeepPool
    data.ThreadPoolExecutor = lambda _: ThreadPoolExecutor(threads)
    import requests.models
    requests.models.CONTENT_CHUNK_SIZE = piece


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv.pop(1))))
    import data as stream_data
    import train_head
    deepen(stream_data)
    print(f"head_lookahead: {DEPTH} chunks in flight for each large family, {THREADS} read threads, pieces of {PIECE} bytes",
          flush=True)
    train_head.main()
