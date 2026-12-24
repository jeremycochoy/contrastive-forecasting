"""One run of train_head.main of a code folder on the batches of dump_batches.py, in place of the Hub stream (cf#513,
the head speed round). The batches go in order from the first file, and again from the first file after --files files.
The flags after -- go to train_head.py (default: --covariates).

The result is one JSON line in --out: the steps per second of the steps --skip + 1 to --steps (a step ends with a sync
of train_head.py, and its time goes from its first call of lr_scale to the next one), the peak memory of the GPU, and
the memory that the cache of torch holds (reserved) at the start of each 100th step.
With --parts, CUDA events give the time of each part of a step on the GPU, and the clock of the CPU gives its time on
the CPU: the data (from the start of the step to the backbone pass), frozen_latents, query_pass, copy_loss (the head
and its loss), the backward, and the update (clip_grad_norm_ and AdamW). "after <part>": from the end of the part to
the next part. With --profile <folder>, torch.profiler
records 3 steps, and the folder gets the table of the kernels by their time on the GPU. With --noise r, each weight of
the head at its init gets a relative noise: w (1 + r z), z from N(0, 1) of a generator of --noise-seed. The CPU
generator of torch, which draws the forecast blocks, does not change.
    python3 head_run.py <code folder> <backbone> <batch folder> --steps 60 --out runs.jsonl [-- --covariates ...]
"""
import argparse
import glob
import json
import os
import statistics
import sys
import tempfile
import time

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

PARTS = ("frozen_latents", "query_pass", "copy_loss")


def saved_batches(folder, files):
    """The generator of the batches of the first ``files`` files of ``folder``, in order, without end. A file loads
    when the stream reaches it."""
    paths = sorted(glob.glob(os.path.join(folder, "batches_*.pt")))[:files]
    if not paths:
        raise SystemExit(f"no batches_*.pt in {folder}")
    while True:
        for path in paths:
            for batch in torch.load(path, weights_only=False):
                yield tuple(t.clone() for t in batch)


class Clock:
    """The marks of each step: (name, CUDA event, CPU time) in the order of the calls."""

    def __init__(self, on):
        self.on, self.steps = on, []

    def mark(self, name):
        if not self.on:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.steps[-1].append((name, event, time.perf_counter()))

    def parts(self, skip):
        """{part: (GPU ms, CPU ms)}: the medians over the steps after ``skip``, from each mark to the next mark."""
        torch.cuda.synchronize()
        out = {}
        for marks, nxt in zip(self.steps[skip:-1], self.steps[skip + 1:]):
            ends = marks[1:] + [nxt[0]]
            for (name, event, t), (_, end, t_end) in zip(marks, ends):
                out.setdefault(name, []).append((event.elapsed_time(end), 1e3 * (t_end - t)))
        return {k: (statistics.median(g for g, _ in v), statistics.median(c for _, c in v)) for k, v in out.items()}


def instrument(train_head, clock, marks, prof, reserved):
    """Wrap lr_scale (the start of a step), the functions of PARTS, clip_grad_norm_ and the AdamW step."""
    lr_scale = train_head.lr_scale

    def step_start(step, recipe, steps):
        marks.append(time.perf_counter())
        if len(marks) % 100 == 0:
            reserved[len(marks)] = round(torch.cuda.memory_reserved() / 2 ** 20)
        clock.steps.append([])
        clock.mark("data")
        if prof is not None and len(marks) > 1:
            prof.step()
        return lr_scale(step, recipe, steps)
    train_head.lr_scale = step_start
    for name in PARTS:
        if hasattr(train_head, name):
            def wrapped(*args, _f=getattr(train_head, name), _name=name, **kwargs):
                clock.mark(_name)
                out = _f(*args, **kwargs)
                clock.mark("backward" if _name == "copy_loss" else f"after {_name}")
                return out
            setattr(train_head, name, wrapped)
    clip = torch.nn.utils.clip_grad_norm_

    def clip_mark(*args, **kwargs):
        clock.mark("update")
        return clip(*args, **kwargs)
    torch.nn.utils.clip_grad_norm_ = clip_mark
    return register_optimizer_step_post_hook(lambda *_: clock.mark("after"))


def add_noise(train_head, noise, seed):
    """make_head of train_head gives heads with a relative noise ``noise`` in each weight."""
    make_head, g = train_head.make_head, torch.Generator().manual_seed(seed)

    def noisy(*args, **kwargs):
        head = make_head(*args, **kwargs)
        with torch.no_grad():
            for p in head.parameters():
                p.mul_(1 + noise * torch.randn(p.shape, generator=g))
        return head
    train_head.make_head = noisy


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("code")
    p.add_argument("backbone")
    p.add_argument("batches", help="the folder of dump_batches.py")
    p.add_argument("--files", type=int, default=1, help="the files of the folder that the run reads")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--skip", type=int, default=20, help="the first steps, which do not count (the compile)")
    p.add_argument("--parts", action="store_true")
    p.add_argument("--profile", help="a folder: the kernel table of 3 steps")
    p.add_argument("--save-dir", help="the folder of the losses CSV and of the head (default: a temporary folder)")
    p.add_argument("--noise", type=float, default=0.0, help="the relative noise of the weights of the head at its init")
    p.add_argument("--noise-seed", type=int, default=1)
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True, help="a JSON lines file: the run adds one line")
    args, flags = p.parse_known_args()
    flags = [f for f in flags if f != "--"] or ["--covariates"]
    sys.path.insert(0, os.path.abspath(args.code))
    import data
    import train_head
    data.real_draw_batches = data.real_batches = lambda *a, **k: saved_batches(args.batches, args.files)
    from torch.profiler import ProfilerActivity, profile, schedule
    prof = None if not args.profile else profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=args.steps - 5, warmup=1, active=3, repeat=1))
    if args.noise:
        add_noise(train_head, args.noise, args.noise_seed)
    clock, marks, reserved = Clock(args.parts), [], {}
    hook = instrument(train_head, clock, marks, prof, reserved)
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        if prof is not None:
            prof.start()
        train_head.main(["--backbone", args.backbone, "--steps", str(args.steps + 1), "--save-every", "1000000",
                         "--log-every", "100", "--save-dir", args.save_dir or tmp, "--run-name", "h"] + flags)
        if prof is not None:
            prof.stop()
    hook.remove()
    step_s = [b - a for a, b in zip(marks[:-1], marks[1:])][args.skip:]
    result = dict(label=args.label, code=os.path.abspath(args.code), flags=" ".join(flags), files=args.files,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, steps_counted=len(step_s),
                  median_step_ms=1e3 * statistics.median(step_s), steps_per_s=len(step_s) / sum(step_s),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20, reserved_mib_by_step=reserved,
                  utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    if args.parts:
        result["parts_gpu_cpu_ms"] = clock.parts(args.skip)
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
    if prof is not None:
        os.makedirs(args.profile, exist_ok=True)
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40, max_name_column_width=100)
        with open(os.path.join(args.profile, "kernels.txt"), "w") as f:
            f.write(table + "\n")
        print(table)


if __name__ == "__main__":
    main()
