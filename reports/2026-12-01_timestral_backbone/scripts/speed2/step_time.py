"""The time of a training step and its peak memory for each setup and each code folder (#513, the second speed round).

Each measurement is a process that runs train.main of the code folder with the flags of the setup: the full loop of a
step, at 256 rows. The setup `real` reads the 4 batches of batches_real.pt in a cycle, the others make their synthetic
rows. A step goes from its start to the start of the next one, and it ends with a wait for the GPU. The first --skip
steps do not count: the compile.

    python3 step_time.py --work /workspace/speed --codes base,c1,c2 --setups align,real,contrastive --out step_time.jsonl
    python3 step_time.py --codes base,c5 --setups align,contrastive --extra "--window 4096" --out step_time_w4096.jsonl
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

import setups


def one(args, code, setup):
    c, spec, work = setups.load_code(args.work / "code" / code), setups.SETUPS[setup], args.work
    if "batches" in spec:
        setups.cycle_batches(c, work / spec["batches"])
    marks, lr_at = [], c.train.lr_at

    def step_start(step, a):                        # the first call of each step
        marks.append(time.perf_counter())
        if len(marks) == args.skip:
            torch.cuda.reset_peak_memory_stats()
        return lr_at(step, a)
    c.train.lr_at = step_start
    with tempfile.TemporaryDirectory() as tmp:
        c.train.main(spec["flags"].split() + args.extra.split()
                     + ["--steps", str(args.skip + args.steps + 1), "--save-every", "1000000000", "--save-at", "",
                        "--log-every", "1000000000", "--save-dir", tmp])
    ms = [1e3 * (b - a) for a, b in zip(marks[:-1], marks[1:])][args.skip:]
    mib = 1 / 2 ** 20
    return dict(code=code, setup=setup, extra=args.extra, label=args.label, first_step_s=marks[1] - marks[0],
                mean_ms=statistics.mean(ms), median_ms=statistics.median(ms), min_ms=min(ms), max_ms=max(ms), steps=len(ms), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                peak_allocated_mib=torch.cuda.max_memory_allocated() * mib,
                peak_reserved_mib=torch.cuda.max_memory_reserved() * mib,
                utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/workspace/speed"))
    p.add_argument("--codes", required=True)
    p.add_argument("--setups", default="align,real,contrastive")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--skip", type=int, default=15)
    p.add_argument("--extra", default="", help="more flags of train.py, which win over those of the setup")
    p.add_argument("--label", default="", help="a note for each line of the output")
    p.add_argument("--out", required=True, help="a JSON lines file: each measurement adds a line")
    p.add_argument("--one", help="<code>:<setup>, the work of one process")
    args = p.parse_args()
    if args.one:
        result = one(args, *args.one.split(":"))
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"{result['code']:<8}{result['setup']:<13}{result['mean_ms']:>8.1f} ms (median {result['median_ms']:.1f}, "
              f"{result['min_ms']:.1f} to {result['max_ms']:.1f}, {result['steps']} steps), peak allocated "
              f"{result['peak_allocated_mib']:.0f} MiB, reserved {result['peak_reserved_mib']:.0f} MiB. First step "
              f"{result['first_step_s']:.0f} s", flush=True)
        return
    for setup in args.setups.split(","):
        for code in args.codes.split(","):
            done = subprocess.run([sys.executable, __file__, "--one", f"{code}:{setup}"] + sys.argv[1:],
                                  capture_output=True, text=True)
            print(done.stdout.splitlines()[-1] if done.returncode == 0 else
                  f"{code} {setup} FAILED: " + " | ".join(done.stderr.splitlines()[-3:])[-600:], flush=True)


if __name__ == "__main__":
    main()
