"""The profile and the speed of the step of train_head.py, the resblock head on a save of the run configuration (#513,
implement brief round 7).

The script runs train_head.main of the code folder --code with the Hub stream (HF_TOKEN in the environment), or with
the same batch at each step (--batch-file, the real rows of make_batch.py). The time of a step: from its start to the
start of the next step (the step ends with a sync). With --profile, torch.profiler records the last 3 steps.

    CUDA_VISIBLE_DEVICES=0 python3 profile_head.py --code <code folder> --backbone X.pth --rows 64 --out head.json
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--skip", type=int, default=15, help="the first steps, which do not count")
    p.add_argument("--batch-file", help="the same rows at each step, else the Hub stream")
    p.add_argument("--extra", default="", help="more flags of train_head.py, separated by spaces")
    p.add_argument("--profile", help="a folder: the profile of the last 3 steps")
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True, help="a JSON lines file: one line is added")
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import data
    import train_head
    if args.batch_file:
        x, freq, seas = torch.load(args.batch_file)

        def batches(batch_size, *a, **k):
            def gen():
                while True:
                    yield x[:batch_size].clone(), freq[:batch_size].clone(), seas[:batch_size].clone()
            return gen()
        data.real_batches = batches
    marks = []
    prof = None
    if args.profile:
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       schedule=schedule(wait=args.steps - 4, warmup=1, active=3, repeat=1))
    lr_scale = train_head.lr_scale

    def step_start(step, recipe, steps):   # the first call of each step
        marks.append(time.perf_counter())
        if prof is not None and len(marks) > 1:
            prof.step()
        return lr_scale(step, recipe, steps)
    train_head.lr_scale = step_start
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        if prof is not None:
            prof.start()
        train_head.main(["--backbone", args.backbone, "--steps", str(args.steps + 1), "--batch-size", str(args.rows),
                         "--save-every", "1000000", "--log-every", "1000000", "--save-dir", tmp, "--run-name", "h"]
                        + args.extra.split())
        if prof is not None:
            prof.stop()
    step_s = [b - a for a, b in zip(marks[:-1], marks[1:])][args.skip:]
    result = dict(label=args.label, code=args.code, rows=args.rows, extra=args.extra, data="fixed" if args.batch_file
                  else "stream", gpu=torch.cuda.get_device_name(), torch=torch.__version__, steps_counted=len(step_s),
                  median_step_s=statistics.median(step_s), steps_per_s=len(step_s) / sum(step_s),
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                  utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
    if prof is not None:
        out = Path(args.profile)
        out.mkdir(parents=True, exist_ok=True)
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=90)
        (out / "head_profile.txt").write_text(table + "\n")
        print(table)


if __name__ == "__main__":
    main()
