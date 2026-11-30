"""The time to make the synthetic rows of one batch of the mix (#489), on the CPU.

1. The 26 composite rows and the 26 crossfade rows of a batch of 256 rows (window 1,024),
   made one batch at a time with no other work: the time of each part.
2. The time that the trainer waits for a batch, with the loader of train.py (a thread makes
   the batches) and a step of ``--step`` seconds. A sleep takes the place of the GPU step.

The real rows are random windows, one in four with left zero padding.
Usage: OMP_NUM_THREADS=3 python3 time_rows.py [--code <cf code folder>] [--batches 200]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
BATCH, WINDOW, REAL, COMPOSITE, CROSSFADE = 256, 1024, 204, 26, 26


def real_rows(n, emit_labels):
    """An endless stream of batches of ``n`` real windows, with labels 0."""
    import torch
    x = torch.from_numpy(np.random.default_rng(0).standard_normal((n, WINDOW, 1)).astype(np.float32))
    x[::4, :300] = 0.0
    labels = torch.zeros(n, dtype=torch.long)
    while True:
        yield x, labels, labels


def report(name, seconds):
    ms = [1000 * s for s in seconds]
    print(f"{name}: median {statistics.median(ms):.1f} ms, mean {statistics.mean(ms):.1f} ms, "
          f"largest {max(ms):.1f} ms ({len(ms)} batches)")


def time_rows(batches):
    """The seconds of the composite rows and of the crossfade rows of each batch."""
    import torch
    from src.dataloader import CompositeCrossfadeLoader
    from src.synthetic_crossfade import generate_crossfade_batch
    loader = CompositeCrossfadeLoader(None, COMPOSITE, CROSSFADE, C=1)
    x_real, _, _ = next(real_rows(REAL, True))
    rng, composite, crossfade = np.random.default_rng(0), [], []
    for _ in range(batches + 1):
        t0 = time.perf_counter()
        x_syn = loader.composite_rows(WINDOW, rng)[0]
        t1 = time.perf_counter()
        generate_crossfade_batch(torch.cat([x_real, x_syn]), CROSSFADE, rng=rng, zero_padding=True)
        composite.append(t1 - t0)
        crossfade.append(time.perf_counter() - t1)
    return composite[1:], crossfade[1:]       # the first batch imports the modules


def time_waits(steps, seconds):
    """The seconds that a trainer with steps of ``seconds`` waits for each batch."""
    from src.dataloader import create_mixed_composite_dataloader
    batches, waits = iter(create_mixed_composite_dataloader(
        repo_id=None, batch_size=BATCH, C=1, mix_ratio=0.1, crossfade_ratio=0.1, seed=0,
        emit_freq_ids=True, zero_padding=True, real_rows=real_rows)), []
    for _ in range(steps + 1):
        t0 = time.perf_counter()
        next(batches)
        waits.append(time.perf_counter() - t0)
        time.sleep(seconds)
    return waits[1:]                          # the first wait starts the thread


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", default=str(REPO), help="the cf code folder")
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--step", type=float, default=0.35, help="the seconds of a training step")
    a = p.parse_args(argv)
    sys.path.insert(0, a.code)
    composite, crossfade = time_rows(a.batches)
    report(f"{COMPOSITE} composite rows", composite)
    report(f"{CROSSFADE} crossfade rows", crossfade)
    report("the synthetic rows of a batch", [a + b for a, b in zip(composite, crossfade)])
    report(f"the wait of the trainer for a batch (steps of {a.step} s)", time_waits(60, a.step))


if __name__ == "__main__":
    main()
