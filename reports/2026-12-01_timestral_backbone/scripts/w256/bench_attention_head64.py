"""The speed of the time attention at head size 64 against 8 heads of 32 (width 256), cf#513.

The benchmark uses the shapes of a training step of run [E]: window 32,768 at patch 16 (2,048 patches), forecast
blocks of 1 to 64 patches, batch 64. A quarter of the rows have left padding, and the products are bf16. The 3 passes
and their counts in a step of 6 + 6 layers are those of bench_attention_head24.py (scripts/sigrege01). All designs run
the kernels of all heads (heads_forward, heads_dq, heads_dkdv) with the configs of kernels.py:
- "8x32": 8 heads of 32 (width 256), the path of [E].
- "4x64": 4 heads of 64, the same width.
- "8x64": 8 heads of 64 (width 512), the path of [F].
The kernels of one head (_attn_fwd) do not run here.

1. --sweep: the configs (BM, BN, G, num_warps, num_stages) of each kernel at head size 64, with --sweep-heads heads.
   Each config runs at the 3 passes: the least of 3 times of 20 CUDA-event repeats. Its time is that of the kernel in
   a training step: the forward of 18 passes, or the backward of 12 passes. Then the 3 fastest configs of each kernel
   get the check, and the fastest that passes it is the config of the kernel. The check also runs float32: a config
   with no room in the shared memory in float32 fails it.
2. The check of tests/test_kernels.py (test_attention) for each design, on --check-rows rows of each pass: in float32,
   each output and gradient to 5e-6 of the float32 torch attention, and in bf16 at most 1.5 times the error of the
   bf16 torch attention.
3. The time of each kernel and of the full step (the forward and the backward of kernels.attention) in --rounds
   interleaved rounds of --repeats CUDA-event repeats: each round times all designs, thus another job on the GPU
   slows each design about equally. The verdict: the attention of one training step at 4x64 is at most 5 % above
   that at 8x32.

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

DESIGNS = {"8x32": (8, 32), "4x64": (4, 64), "8x64": (8, 64)}   # (heads, head size)
LIMIT = 1.05                      # the most time at 4x64 for the time at 8x32
KERNELS = ("fwd", "dq", "dkdv")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batch", type=int, default=64, help="the rows N (the batch of [E])")
    p.add_argument("--tokens", type=int, default=2048, help="the patches of a window (32,768 / 16)")
    p.add_argument("--block", type=int, default=64, help="the longest forecast block in patches")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--check-rows", type=int, default=2, help="the rows of the check (the torch attention is dense)")
    p.add_argument("--sweep", action="store_true", help="first search the configs of the head size 64")
    p.add_argument("--sweep-heads", type=int, default=4, help="the heads of 64 of the sweep")
    p.add_argument("--sweep-kernels", default="fwd,dq,dkdv", help="the kernels of the sweep, the others keep their "
                                                                  "configs of kernels.py")
    return p.parse_args(argv)


def config_names(head):
    """The names in kernels.py of the configs of _heads_fwd, _heads_dq and _heads_dkdv at this head size."""
    return ("HEADS64_FWD", "HEADS64_DQ", "HEADS64_DKDV") if head == 64 else ("HEADS_FWD", "HEADS_DQ", "HEADS_DKDV")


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
        """{kernel: fn} of the kernels of all heads with these configs (None: those of kernels.py)."""
        K, iv, (q, k, v, do), s = self.K, self.iv, (self.q, self.k, self.v, self.do), self.scale
        o, lse = K.heads_forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0])
        _, delta = K.heads_dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1])
        return {"fwd": lambda: K.heads_forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0]),
                "dq": lambda: K.heads_dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1]),
                "dkdv": lambda: K.heads_dkdv(q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse, do, delta,
                                             iv.n_ctx, s, configs[2])}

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
    """The configs (BM, BN, G, num_warps, num_stages) of the sweep of a kernel. A 3D dot of Triton puts all its warps
    on the axis of the heads (warpsPerCTA [num_warps, 1, 1]): more warps than heads repeat the work, and fewer warps
    hold 2 heads in the registers of one warp. Thus G warps. At head size 64, the registers of one warp hold the
    tiles of one head: 16 or 32 tokens (fwd, dq) or keys (dkdv)."""
    tiles = ((16, 16), (16, 32), (16, 64), (32, 16), (32, 32), (32, 64))
    if kernel == "dkdv":
        tiles = ((16, 16), (32, 16), (64, 16), (16, 32), (32, 32), (64, 32))
    return [(bm, bn, G, G, st) for (bm, bn), G, st in itertools.product(tiles, (1, 2, 4), (1, 2, 3))]


def timed_min(fn, times=3, repeats=20):
    """The least of ``times`` CUDA-event times of fn (B.timed): another job on the GPU can only slow a time."""
    return min(B.timed(fn, repeats) for _ in range(times))


def sweep(K, masks, args, device):
    """The fastest config of each kernel at head size 64 that passes the check. -> [fwd, dq, dkdv]."""
    heads, head = args.sweep_heads, 64
    passes = {name: Pass(K, iv, skip, args.tokens * (1 if name == "context" else 2), heads, head, args.batch, device)
              for name, (iv, skip, _, _) in masks.items()}
    default = [getattr(K, n) for n in config_names(head)]
    best = []
    for index, kernel in enumerate(KERNELS):
        if kernel not in args.sweep_kernels.split(","):
            best.append(default[index])
            continue
        timed = []
        for config in sweep_configs(kernel):
            configs = list(default)
            configs[index] = config
            record = {"phase": "sweep", "heads": heads, "head": head, "kernel": kernel, "config": config}
            try:
                ms = {name: timed_min(p.calls(configs)[kernel]) for name, p in passes.items()}
                record.update(ms=ms, step_ms=B.step_time(ms, kernel))
                timed.append((record["step_ms"], config))
            except Exception as e:      # no room in the registers or in the shared memory
                record.update(error=f"{type(e).__name__}: {str(e)[:200]}")
            B.write(args.out, record)
        for step_ms, config in sorted(timed)[:3]:
            configs = [None, None, None]
            configs[index] = config
            try:
                ok, err32, ratio16 = check(K, masks, heads, head, configs, args.check_rows)
                record = {"check": ok, "err32": err32, "ratio16": ratio16}
            except Exception as e:      # float32: no room in the shared memory
                ok, record = False, {"check": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            B.write(args.out, {"phase": "sweep check", "kernel": kernel, "config": config, "step_ms": step_ms,
                               **record})
            if ok:
                best.append(config)
                break
        else:
            best.append(default[index])
    B.write(args.out, {"phase": "sweep best", "heads": heads, "head": head, "configs": best})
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
                       "configs": {head: [getattr(K, n) for n in config_names(head)] for head in (32, 64)}})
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
    """The JSONL records of the median times, a table, and the verdict of 4x64 against 8x32. The median of the rounds
    gives the verdict. The least time of the rounds (the round with the least load of another job) is also given."""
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
    ratio = total["4x64"] / total["8x32"]
    B.write(args.out, {"phase": "verdict", "ratio_4x64_8x32": ratio, "limit": LIMIT, "pass": ratio <= LIMIT,
                       "ratio_8x64_8x32": total["8x64"] / total["8x32"],
                       "least_ratio_4x64_8x32": least["4x64"] / least["8x32"]})


if __name__ == "__main__":
    main()
