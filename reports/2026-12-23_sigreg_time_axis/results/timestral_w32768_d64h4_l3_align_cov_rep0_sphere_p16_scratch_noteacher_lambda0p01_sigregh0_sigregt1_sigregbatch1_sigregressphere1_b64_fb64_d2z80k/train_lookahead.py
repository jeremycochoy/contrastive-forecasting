"""train.py with more Hub reads in flight, for a trainer on a box with no local copy of GiftEvalPretrain (cf#513, cf-513v,
2026-12-15). As head_lookahead.py of this folder: DEPTH chunks in flight for each large family (HEAD_LOOKAHEAD) and
THREADS read threads. A pool draws its chunks with its own generator in the order of the reads, so the chunks, the windows
and the batches stay the same. The code of the run does not change: the first argument is its train.py, and that file gets
the other arguments.
  HEAD_LOOKAHEAD=4 python3 train_lookahead.py <code folder>/train.py <the flags of train.py>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_lookahead import DEPTH, THREADS, deepen  # noqa: E402

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv.pop(1))))
    import data as stream_data
    import train
    deepen(stream_data)
    print(f"train_lookahead: {DEPTH} chunks in flight for each large family, {THREADS} read threads", flush=True)
    train.main()
