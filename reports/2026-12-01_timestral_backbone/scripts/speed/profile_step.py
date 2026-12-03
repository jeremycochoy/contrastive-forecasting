"""The profile of the training step of train.py at the run configuration (#513, implement brief round 7).

The script runs train.main of the code folder --code (the old or the new code) for --wait + --active steps, with the
Hub stream (HF_TOKEN in the environment). torch.profiler records the last --active steps. Labels from this script name
the parts of the step: the data wait, the input block, the student and teacher encoders, the query pass, each loss
term, the backward, the optimizer and the EMA update. The script changes no code of the folder: it wraps its functions.

Results in --out: profile.txt (the step times, the GPU busy share, the parts, the top kernels) and profile.json.

    CUDA_VISIBLE_DEVICES=0 python3 profile_step.py --code <code folder> --batch-size 64 --out <folder>
"""
import argparse
import functools
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096"]   # the run configuration, with --loss


def labelled(fn, name):
    """fn inside a profiler label."""
    @functools.wraps(fn)
    def run(*a, **k):
        with record_function(name):
            return fn(*a, **k)
    return run


def add_labels(train, data, L, M, waits):
    """Wrap the parts of the step in labels. The data wait goes to `waits`."""
    for module, name, label in ((train, "sign_flip", "batch: sign flip"), (train, "mixup", "batch: mixup"),
                                (train, "query_forecasts", "query pass (forecaster)"),
                                (train, "pooled_terms", "loss: pooled terms"), (train, "paper_draw", "paper draw"),
                                (L, "rep_loss", "loss: L_rep"), (L, "align_loss", "loss: L_align"),
                                (L, "sigreg", "loss: SIGReg"), (L, "xs_lse", "loss: series negatives"),
                                (L, "hh_lse", "loss: times negatives"), (L, "xx_lse", "loss: channel negatives"),
                                (L, "contrastive_losses", "loss: joint"), (train, "save", "save")):
        if hasattr(module, name):
            setattr(module, name, labelled(getattr(module, name), label))
    encode = M.TimestralBackbone.encode

    def encode_labelled(self, xr, pad=None, teacher=False):
        with record_function("teacher encoder" if teacher else "student encoder"):
            return encode(self, xr, pad, teacher)
    M.TimestralBackbone.encode = encode_labelled
    for cls, name, label in ((M.CausalNorm, "forward", "input block"),
                             (M.Backbone, "update_teacher", "EMA update"),
                             (torch.Tensor, "backward", "backward")):
        setattr(cls, name, labelled(getattr(cls, name), label))
    build = train.build

    def build_labelled(*a, **k):
        model, opt = build(*a, **k)
        opt.step = labelled(opt.step, "optimizer step")
        return model, opt
    train.build = build_labelled
    batches = data.batches

    def timed_batches(*a, **k):
        items = batches(*a, **k)

        def gen():
            while True:
                t = time.perf_counter()
                with record_function("data wait"):
                    item = next(items)
                waits.append(time.perf_counter() - t)
                yield item
        return gen()
    data.batches = timed_batches


def on_gpu(event):
    return str(getattr(event, "device_type", "")).endswith("CUDA")


def kernel_rows(averages):
    """[(name, self GPU ms in total, count)] of the GPU kernels and copies, without the labels."""
    rows = [(e.key, e.self_device_time_total / 1e3, e.count) for e in averages
            if on_gpu(e) and e.self_device_time_total > 0 and e.key not in LABELS
            and not e.key.startswith("ProfilerStep")]
    return sorted(rows, key=lambda r: -r[1])


def part_rows(averages, active):
    """{label: CPU ms, GPU ms (the span of its kernels), calls}, each a step. The kernels of the backward run in
    another thread: the GPU time of the label backward does not hold them."""
    parts = {}
    for e in averages:
        if e.key in LABELS:
            part = parts.setdefault(e.key, dict(cpu_ms=0.0, gpu_ms=0.0, count=0.0))
            if on_gpu(e):
                part["gpu_ms"] += e.device_time_total / 1e3 / active
            else:
                part["cpu_ms"] += e.cpu_time_total / 1e3 / active
                part["count"] += e.count / active
    return parts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the folder of the code to profile")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--loss", choices=("align", "contrastive"), default="align")
    p.add_argument("--wait", type=int, default=10, help="steps before the profile: the CUDA start, the stream")
    p.add_argument("--active", type=int, default=3)
    p.add_argument("--extra", default="", help="more flags of train.py, separated by spaces")
    p.add_argument("--trace", action="store_true", help="also write the Chrome trace")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import data
    import loss as L
    import model as M
    import train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    waits, marks = [], []
    add_labels(train, data, L, M, waits)
    sched = schedule(wait=args.wait - 1, warmup=1, active=args.active, repeat=1)
    prof = profile(activities=[ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * torch.cuda.is_available(),
                   schedule=sched)
    lr_at = train.lr_at

    def step_start(step, a):   # the first call of each step
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        marks.append(time.perf_counter())
        if len(marks) > 1:
            prof.step()
        return lr_at(step, a)
    train.lr_at = step_start
    steps = args.wait + args.active + 1
    with tempfile.TemporaryDirectory() as tmp, prof:
        train.main(RUN + ["--loss", args.loss, "--batch-size", str(args.batch_size), "--steps", str(steps),
                          "--save-every", "1000000", "--save-at", "", "--log-every", "1000000",
                          "--save-dir", tmp, "--run-name", "prof"] + args.extra.split())
    step_s = [b - a for a, b in zip(marks[:-1], marks[1:])]
    active = step_s[args.wait:args.wait + args.active]
    averages = prof.key_averages()
    kernels = kernel_rows(averages)
    gpu_ms = sum(r[1] for r in kernels) / args.active
    parts = part_rows(averages, args.active)
    result = dict(code=args.code, batch_size=args.batch_size, loss=args.loss, extra=args.extra,
                  gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", torch=torch.__version__,
                  step_s_all=step_s, step_s_active=active, data_wait_s=waits,
                  gpu_kernel_ms_per_step=gpu_ms, parts=parts,
                  top_kernels=[dict(name=n, ms_per_step=ms / args.active, calls_per_step=c / args.active)
                               for n, ms, c in kernels[:40]],
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_available() else 0)
    (out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [f"code {args.code}, {args.batch_size} rows, loss {args.loss} {args.extra}",
             f"GPU {result['gpu']}, torch {torch.__version__}, peak reserved {result['peak_reserved_mib']:.0f} MiB",
             f"step wall time (profiled steps): {' '.join(f'{s:.3f}' for s in active)} s",
             f"step wall time (steps 2 to {args.wait}): {' '.join(f'{s:.3f}' for s in step_s[1:args.wait])} s",
             f"data wait in the profiled steps: {' '.join(f'{w:.3f}' for w in waits[args.wait:args.wait + args.active])} s",
             f"GPU kernels: {gpu_ms:.1f} ms a step, {gpu_ms / 1e3 / (sum(active) / len(active)):.0%} of the wall time",
             "", f"{'part':<28}{'CPU ms':>10}{'GPU ms':>10}{'calls':>8}"]
    lines += [f"{k:<28}{v['cpu_ms']:>10.1f}{v['gpu_ms']:>10.1f}{v['count']:>8.1f}"
              for k, v in sorted(parts.items(), key=lambda kv: -kv[1]['gpu_ms'])]
    lines += ["", f"{'GPU ms a step':>14}{'calls':>8}  kernel"]
    lines += [f"{ms / args.active:>14.1f}{c / args.active:>8.0f}  {n[:150]}" for n, ms, c in kernels[:40]]
    (out / "profile.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if args.trace:
        prof.export_chrome_trace(str(out / "trace.json"))
        subprocess.run(["gzip", "-f", str(out / "trace.json")], check=True)


LABELS = {"batch: sign flip", "batch: mixup", "query pass (forecaster)", "loss: pooled terms", "paper draw",
          "loss: L_rep", "loss: L_align", "loss: SIGReg", "loss: series negatives", "loss: times negatives",
          "loss: channel negatives", "loss: joint", "save", "student encoder", "teacher encoder", "input block",
          "EMA update", "backward", "optimizer step", "data wait"}

if __name__ == "__main__":
    main()
