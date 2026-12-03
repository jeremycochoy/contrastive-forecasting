"""Cold check of the fast code on the GPU of a box, next to the run (cf#513, run brief round 5): a few steps of
train.main of --code at --rows rows of 4,096 values with the loss of the run, from a save of the run (--resume: the
weights, AdamW, the step) and on a fixed batch (the first --rows rows of --batch-file, as bench_step.py). The defaults
of the code give the fast path (--kernels fused, --compile true). It prints the flags, the loss and the time of each
step (the first step compiles), the peak memory of torch and "COLD CHECK: PASS" (each loss and each loss part finite)
or "COLD CHECK: FAIL". The saves of the check go to --out (a final save at its end).
    python3 cold_check.py --code <code folder> --loss contrastive --rows 16 --steps 6 --resume <save> \
        --batch-file batch_256x4096.pt --out <folder>
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch

RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True)
    p.add_argument("--loss", choices=("align", "contrastive"), required=True)
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--resume")
    p.add_argument("--batch-file", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.code).resolve()))
    import data
    import train
    x, freq, seas = torch.load(a.batch_file)

    def batches(*args, **kw):
        def gen():
            while True:
                yield x[:a.rows].clone(), freq[:a.rows].clone(), seas[:a.rows].clone()
        return gen()
    data.batches = batches
    start = 0
    if a.resume:
        start = torch.load(a.resume[:-4] + "_optimizer.pth", map_location="cpu", weights_only=False)["step"]
    marks = []
    lr_at = train.lr_at

    def step_start(step, args):   # the first call of each step
        marks.append(time.perf_counter())
        return lr_at(step, args)
    train.lr_at = step_start
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    argv = RUN + ["--loss", a.loss, "--batch-size", str(a.rows), "--steps", str(start + a.steps),
                  "--save-every", "1000000", "--save-at", "", "--log-every", "1", "--save-dir", str(out),
                  "--run-name", "cold"] + (["--resume", a.resume] if a.resume else [])
    run = train.parse_args(argv)
    print(f"code {a.code}, {torch.cuda.get_device_name()}, torch {torch.__version__}; flags {' '.join(argv)}; "
          f"kernels {run.kernels}, compile {run.compile}, dropout {run.dropout}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train.main(argv)
    marks.append(time.perf_counter())
    rows = list(csv.DictReader(open(next(out.glob("cold*_losses.csv")))))
    finite = all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k not in ("step",) and v != "")
    for r, (s, e) in zip(rows, zip(marks[:-1], marks[1:])):
        parts = ", ".join(f"{k} {float(v):.5g}" for k, v in r.items()
                          if k not in ("step", "loss", "hf_rows_consumed", "synth_rows_consumed") and v != "")
        print(f"step {r['step']}: loss {float(r['loss']):.5g} ({e - s:.2f} s; {parts})")
    print(f"start to the end of the last step: {marks[-1] - t0:.1f} s; peak torch reserved "
          f"{torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB, allocated {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
    ok = finite and len(rows) == a.steps
    print("COLD CHECK: " + ("PASS" if ok else f"FAIL (finite {finite}, {len(rows)} of {a.steps} steps)"), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
