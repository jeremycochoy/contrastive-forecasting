"""The speed of the time attention at head size 64 against head size 32 at the same count of heads, cf#513.

The benchmark uses the shapes of a training step of run [E]: window 32,768 at patch 16 (2,048 patches), forecast
blocks of 1 to 64 patches, batch 64. A quarter of the rows have left padding, and the products are bf16. The 3 passes
and their counts in a step of 6 + 6 layers are those of bench_attention_head24.py (scripts/sigrege01). The designs:
- "4x32" and "8x32": 4 and 8 heads of 32 (width 128 and 256) on the kernels of all heads (heads_forward, heads_dq,
  heads_dkdv), the path of [E] at 8 heads.
- "4x64" and "8x64": 4 and 8 heads of 64 (width 256 and 512) on the kernels of the head size 64 (head64_forward,
  head64_dq, head64_dkdv), the path of [F] at 8 heads.
The kernels of one head (_attn_fwd) do not run here.

1. --sweep: the configs (BM, BN, num_warps, num_stages) of each kernel of the head size 64, at --sweep-heads heads.
   Each config runs at the 3 passes: the least of 3 times of 10 CUDA-event repeats. Its time is that of the kernel in
   a training step: the forward of 18 passes, or the backward of 12 passes. A config 3 times slower than the fastest
   one in a first call gets no repeats. Then the FINALISTS fastest configs of each kernel run again in CYCLES
   cycles: each cycle times one call of each finalist at each pass, thus another job on the GPU slows each finalist
   about equally. The config with the least median time that passes the check is the config of the kernel.
2. The check of tests/test_kernels.py (test_attention) for each design, on --check-rows rows of each pass: in float32,
   each output and gradient to 5e-6 of the float32 torch attention, and in bf16 at most 1.5 times the error of the
   bf16 torch attention. float32 runs the config HEAD64_FLOAT32 of kernels.py at the head size 64.
3. The time of each kernel and of the full step (the forward and the backward of kernels.attention) in --rounds
   interleaved rounds of --repeats CUDA-event repeats: each round times all designs. The verdict: at the same count
   of heads, the attention of one training step at head size 64 is at most LIMIT times that at head size 32.

    python3 bench_attention_head64.py --code <dir of kernels.py> --out <file.jsonl> [--sweep]
"""
import argparse
import itertools
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sigrege01"))
import bench_attention_head24 as B    # noqa: E402

DESIGNS = {"4x32": (4, 32), "4x64": (4, 64), "8x32": (8, 32), "8x64": (8, 64)}   # (heads, head size)
PAIRS = (("4x64", "4x32"), ("8x64", "8x32"))   # (head size 64, head size 32) at the same count of heads
LIMIT = 1.10                      # the most time at head size 64 for the time at head size 32
KERNELS = ("fwd", "dq", "dkdv")
FINALISTS = 10                    # the configs of each kernel that run again in interleaved cycles
CYCLES = 60                       # the cycles of the finalists


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batch", type=int, default=64, help="the rows N (the batch of [E])")
    p.add_argument("--tokens", type=int, default=2048, help="the patches of a window (32,768 / 16)")
    p.add_argument("--block", type=int, default=64, help="the longest forecast block in patches")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--check-rows", type=int, default=2, help="the rows of the check (the torch attention is dense)")
    p.add_argument("--sweep", action="store_true", help="first search the configs of the head size 64")
    p.add_argument("--sweep-heads", type=int, default=8, help="the heads of 64 of the sweep")
    p.add_argument("--sweep-kernels", default="fwd,dq,dkdv", help="the kernels of the sweep, the others keep their "
                                                                  "configs of kernels.py")
    return p.parse_args(argv)


def config_names(head):
    """The names in kernels.py of the configs of the forward, dQ and dK/dV kernels at this head size."""
    return ("HEAD64_FWD", "HEAD64_DQ", "HEAD64_DKDV") if head == 64 else ("HEADS_FWD", "HEADS_DQ", "HEADS_DKDV")


def with_configs(K, head, configs):
    """Set the configs (None: keep) of this head size in kernels.py. -> the old configs."""
    names = config_names(head)
    old = [getattr(K, n) for n in names]
    for n, c in zip(names, configs):
        if c is not None:
            setattr(K, n, tuple(c))
    return old


def step_masks(TB, N, T, block, check_rows, device, seed=0):
    """{pass: (the Intervals of the N rows, skip, the dense mask of the first check_rows rows, their Intervals)} of
    the 3 passes. The rows and the blocks are those of bench_attention_head24.step_masks with the same seed."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(N, T, dtype=torch.bool)
    rows = torch.arange(0, N, 4)
    pad[rows] = torch.arange(T)[None] < torch.randint(0, T, (len(rows), 1), generator=g)
    valid = TB.key_validity(pad)
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, block, g)
    active = TB.reading_queries(anchor, active, valid)
    valid, anchor, active = valid.to(device), anchor.to(device), active.to(device)
    c = slice(0, check_rows)
    iv_context, iv_two = TB.intervals(valid), TB.intervals(valid, anchor, active)
    check_context, check_two = TB.intervals(valid[c]), TB.intervals(valid[c], anchor[c], active[c])
    two = TB.dhf_mask(anchor[c], active[c], valid[c])
    return {"context": (iv_context, 0, TB.context_mask(valid[c]), check_context), "two": (iv_two, 0, two, check_two),
            "queries": (iv_two, T, two, check_two)}


class Pass:
    """The bf16 tensors of one pass at the heads of a design: q, k, v, do."""

    def __init__(self, K, iv, skip, S, heads, head, N, device):
        self.K, self.iv, self.head = K, iv, head
        self.q, self.k, self.v, self.do = B.inputs(N, S, skip, heads, head, torch.bfloat16, device)
        self.scale = head ** -0.5

    def calls(self, configs):
        """{kernel: fn} of the kernels of this head size with these configs (None: those of kernels.py)."""
        K, iv, (q, k, v, do), s = self.K, self.iv, (self.q, self.k, self.v, self.do), self.scale
        if self.head == 64:
            forward, dq, dkdv = K.head64_forward, K.head64_dq, K.head64_dkdv
        else:
            forward, dq, dkdv = K.heads_forward, K.heads_dq, K.heads_dkdv
        o, lse = forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0])
        _, delta = dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1])
        return {"fwd": lambda: forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0]),
                "dq": lambda: dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1]),
                "dkdv": lambda: dkdv(q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse, do, delta, iv.n_ctx, s,
                                     configs[2])}

    def step(self):
        """The forward and the backward of kernels.attention, with the configs of kernels.py."""
        q, k, v = (t.detach().requires_grad_(True) for t in (self.q, self.k, self.v))
        return lambda: torch.autograd.grad(self.K.attention(q, k, v, *self.iv), (q, k, v), self.do)


def check(K, masks, heads, head, configs, rows):
    """The check of test_attention on the first ``rows`` rows of each pass, with these configs. -> (passed, the worst
    float32 error, the worst ratio of the bf16 errors)."""
    old = with_configs(K, head, configs)
    worst32, worst16 = 0.0, 0.0
    try:
        for _, skip, mask, iv in masks.values():
            full = B.inputs(rows, mask.shape[-1], skip, heads, head, torch.float32, mask.device)
            half = tuple(t.bfloat16() for t in full)
            exact, torch_half = (B.outputs(lambda q, k, v: B.sdpa(q, k, v, mask, skip), *x) for x in (full, half))
            fused = lambda q, k, v: K.attention(q, k, v, *iv)
            worst32 = max([worst32] + [B.rel(a, b) for a, b in zip(B.outputs(fused, *full), exact)])
            worst16 = max([worst16] + [B.rel(a, c) / B.rel(b, c)
                                       for a, b, c in zip(B.outputs(fused, *half), torch_half, exact)])
    finally:
        with_configs(K, head, old)
    return worst32 < 5e-6 and worst16 < 1.5, worst32, worst16


def sweep_configs(kernel):
    """The configs (BM, BN, num_warps, num_stages) of the sweep of a kernel: BM tokens and BN keys, the warps of the
    program share the tiles of its head."""
    tiles = ((32, 32), (32, 64), (64, 32), (64, 64), (128, 32), (128, 64), (64, 128), (128, 128))
    if kernel == "dkdv":
        tiles = ((16, 32), (16, 64), (32, 32), (32, 64), (64, 32), (64, 64), (16, 128), (32, 128), (64, 128))
    return [(bm, bn, w, st) for (bm, bn), w, st in itertools.product(tiles, (2, 4, 8), (1, 2, 3))]


def timed_min(fn, times=3, repeats=10):
    """The least of ``times`` CUDA-event times of fn (B.timed): another job on the GPU can only slow a time."""
    return min(B.timed(fn, repeats) for _ in range(times))


def sweep_kernel(K, passes, kernel, default, args):
    """The configs of the sweep of one kernel, fastest first: [(the time of a training step, config)]."""
    index, timed, best_first = KERNELS.index(kernel), [], float("inf")
    for config in sweep_configs(kernel):
        configs = list(default)
        configs[index] = config
        record = {"phase": "sweep", "heads": args.sweep_heads, "kernel": kernel, "config": config}
        try:
            fns = {name: p.calls(configs)[kernel] for name, p in passes.items()}
            first = B.step_time({name: B.timed(fn, 1) for name, fn in fns.items()}, kernel)
            best_first = min(best_first, first)
            if first > 3 * best_first:
                record.update(first_step_ms=first, slow=True)
            else:
                ms = {name: timed_min(fn) for name, fn in fns.items()}
                record.update(ms=ms, step_ms=B.step_time(ms, kernel))
                timed.append((record["step_ms"], config))
        except Exception as e:      # no room in the registers or in the shared memory
            record.update(error=f"{type(e).__name__}: {str(e)[:200]}")
        B.write(args.out, record)
    return sorted(timed)


def timed_once(fn):
    """The CUDA-event time of one call of fn in ms."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def final_round(K, passes, kernel, default, finalists, args):
    """The finalists of one kernel in CYCLES interleaved cycles: [(the median time of a training step, config)]."""
    index, fns = KERNELS.index(kernel), {}
    for config in finalists:
        configs = list(default)
        configs[index] = config
        fns[config] = {name: p.calls(configs)[kernel] for name, p in passes.items()}
    times = {(config, name): [] for config in finalists for name in passes}
    for _ in range(CYCLES):
        for config, by_pass in fns.items():
            for name, fn in by_pass.items():
                times[(config, name)].append(timed_once(fn))
    median = lambda ms: sorted(ms)[len(ms) // 2]
    steps = {config: B.step_time({name: median(times[(config, name)]) for name in passes}, kernel)
             for config in finalists}
    for config, step_ms in steps.items():
        B.write(args.out, {"phase": "sweep final", "kernel": kernel, "config": config, "median_step_ms": step_ms,
                           "least_step_ms": B.step_time({name: min(times[(config, name)]) for name in passes},
                                                        kernel)})
    return sorted((step_ms, config) for config, step_ms in steps.items())


def sweep(K, masks, args, device):
    """The fastest config of each kernel at head size 64 that passes the check. -> [fwd, dq, dkdv]."""
    heads = args.sweep_heads
    passes = {name: Pass(K, iv, skip, args.tokens * (1 if name == "context" else 2), heads, 64, args.batch, device)
              for name, (iv, skip, _, _) in masks.items()}
    default = [getattr(K, n) for n in config_names(64)]
    best = list(default)
    for index, kernel in enumerate(KERNELS):
        if kernel not in args.sweep_kernels.split(","):
            continue
        finalists = [config for _, config in sweep_kernel(K, passes, kernel, best, args)[:FINALISTS]]
        for step_ms, config in final_round(K, passes, kernel, best, finalists, args):
            configs = [None, None, None]
            configs[index] = config
            ok, err32, ratio16 = check(K, masks, heads, 64, configs, args.check_rows)
            B.write(args.out, {"phase": "sweep check", "kernel": kernel, "config": config, "median_step_ms": step_ms,
                               "check": ok, "err32": err32, "ratio16": ratio16})
            if ok:
                best[index] = config
                break
    B.write(args.out, {"phase": "sweep best", "heads": heads, "configs": best})
    return best


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels as K
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False         # the float32 products of the checks
    device = torch.device("cuda")
    masks = step_masks(TB, args.batch, args.tokens, args.block, args.check_rows, device)
    if args.sweep:
        with_configs(K, 64, sweep(K, masks, args, device))
    B.write(args.out, {"phase": "setup", "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "triton": __import__("triton").__version__, "batch": args.batch, "tokens": args.tokens,
                       "block": args.block, "code": args.code, "heads_sizes": list(K.HEADS_SIZES),
                       "configs": {head: [getattr(K, n) for n in config_names(head)] for head in (32, 64)},
                       "float32_config_64": K.HEAD64_FLOAT32})
    calls = {}
    for design, (heads, head) in DESIGNS.items():
        ok, err32, ratio16 = check(K, masks, heads, head, [None] * 3, args.check_rows)
        B.write(args.out, {"phase": "check", "design": design, "check": ok, "err32": err32, "ratio16": ratio16})
        for name, (iv, skip, _, _) in masks.items():
            p = Pass(K, iv, skip, args.tokens * (1 if name == "context" else 2), heads, head, args.batch, device)
            calls.update({(design, kernel, name): fn for kernel, fn in p.calls([None] * 3).items()})
            calls[(design, "step", name)] = p.step()
    times = {key: [] for key in calls}
    for _ in range(args.rounds):
        for key, fn in calls.items():
            times[key].append(B.timed(fn, args.repeats))
    report(args, times, masks)
    B.write(args.out, {"phase": "memory", "max_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                       "max_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20})


def training_step_ms(times, design, pick):
    """The attention time of one training step of 6 + 6 layers (bench_attention_head32.training_step_ms), from the
    time ``pick`` of the rounds of each call: each pass with a backward adds its full step, and each pass with no
    backward (the teacher) adds its forward."""
    passes, backward = B.FORWARD_PASSES, B.BACKWARD_PASSES
    return sum(pick(times[(design, "step", p)]) * backward[p]
               + pick(times[(design, "fwd", p)]) * (passes[p] - backward[p]) for p in passes)


def report(args, times, masks):
    """The JSONL records of the median times, a table, and the verdict of head size 64 against head size 32 at the
    same count of heads. The median of the rounds gives the verdict. The least time of the rounds (the round with
    the least load of another job) is also given."""
    median = lambda ms: sorted(ms)[len(ms) // 2]
    for (design, kernel, name), ms in times.items():
        B.write(args.out, {"phase": "final", "design": design, "kernel": kernel, "pass": name, "ms": ms,
                           "median_ms": median(ms)})
    print("\nThe median ms of each kernel at the 3 passes, and the attention of one training step (6 + 6 layers):")
    total, least = {}, {}
    for design in DESIGNS:
        row = [" ".join(f"{p}={median(times[(design, kernel, p)]):.3f}" for p in masks)
               for kernel in (*KERNELS, "step")]
        total[design], least[design] = (training_step_ms(times, design, pick) for pick in (median, min))
        B.write(args.out, {"phase": "step", "design": design, "training_step_ms": total[design],
                           "least_training_step_ms": least[design]})
        print(f"{design:5s} | " + " | ".join(row) + f" | training step {total[design]:.2f} ms "
              f"(least {least[design]:.2f} ms)")
    ratios = {f"ratio_{a}_{b}": total[a] / total[b] for a, b in PAIRS}
    B.write(args.out, {"phase": "verdict", **ratios, "limit": LIMIT, "pass": all(r <= LIMIT for r in ratios.values()),
                       **{f"least_ratio_{a}_{b}": least[a] / least[b] for a, b in PAIRS}})


if __name__ == "__main__":
    main()
