"""cf#513, 2026-12-21 (run_small_elisa_brief.md: "Measure the first 600 steps of each trainer: steps a second, data wait,
peak memory"): the data wait of the trainer of a small run. train.py takes its batches from one iterator of data.batches
(next(batches) at each step). install() puts a timer around each next() of that iterator: the items and their order do
not change. Each EVERY steps, a line goes to logs/data_wait.tsv of the run folder: unix time, steps of the iterator, the
seconds of the EVERY next() calls, the seconds of the EVERY steps (wall time). The data wait = the third column divided
by the fourth. train_lookahead.py of the small runs calls install() in its __main__ block.
"""
import time

EVERY = 100


def install(data, path, every=EVERY):
    real = data.batches

    def batches(*args, **kwargs):
        items = real(*args, **kwargs)

        def timed():
            n, wait, t0 = 0, 0.0, time.perf_counter()
            while True:
                t = time.perf_counter()
                try:
                    item = next(items)
                except StopIteration:
                    return
                wait += time.perf_counter() - t
                n += 1
                if n % every == 0:
                    now = time.perf_counter()
                    with open(path, "a") as f:
                        f.write(f"{int(time.time())}\t{n}\t{wait:.3f}\t{now - t0:.3f}\n")
                    wait, t0 = 0.0, now
                yield item
        return timed()

    data.batches = batches
