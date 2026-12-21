"""train_head.py with more Hub reads in flight, for a box with a slow read of each chunk (cf#513, cf-513s).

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


def deepen(data, depth=DEPTH, threads=THREADS):
    """Give the stream of the module `data` the look-ahead `depth` and `threads` read threads."""
    class DeepPool(data.StreamingPool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pending.extend(self.submit() for _ in range(depth - 1))

    data.StreamingPool = DeepPool
    data.ThreadPoolExecutor = lambda _: ThreadPoolExecutor(threads)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv.pop(1))))
    import data as stream_data
    import train_head
    deepen(stream_data)
    print(f"head_lookahead: {DEPTH} chunks in flight for each large family, {THREADS} read threads", flush=True)
    # cf#513, 2026-12-21: the GPU memory of the head on elisa GPU 0 (head_memlog.py). The trainer imports this file as a
    # module, thus this block does not run for the trainer. sys.path holds the folder of this file (the run folder).
    import head_memlog
    head_memlog.start(head_memlog.path_of(sys.argv, os.path.dirname(os.path.abspath(__file__))))
    try:
        train_head.main()
    except BaseException:
        head_memlog.report("at the error")
        raise
    head_memlog.report("at the end")
