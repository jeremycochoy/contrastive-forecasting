"""The attention time of one training step with other backward tiles at head size 64, under one load, cf#513.

The shapes are those of bench_attention_head64.py: a training step of run [E] (window 32,768 at patch 16, forecast
blocks of 1 to 64 patches, batch 64, bf16). A design is a count of heads, a head size, and the configs (BM, BN,
num_warps, num_stages) of dQ and dK/dV at head size 64 (None: the configs of kernels.py, commit 1bf9dba2):
- "4x32", "8x32": the kernels of all heads.
- "4x64", "8x64": the kernels of the head size 64.
- "4x64 64x64 8w", "8x64 64x64 8w": dQ and dK/dV with tiles of 64 tokens and 64 keys, 8 warps and 1 stage.
- "8x64 dq 64x32": dQ with tiles of 64 tokens and 32 keys, 4 warps and 2 stages.
Each round times each design at the 3 passes. Thus another job on the GPU slows each design about equally. The
designs take views of one set of inputs, thus the memory is that of the largest design.

1. The check of tests/test_kernels.py on --check-rows rows of each pass, for each design of the head size 64.
2. --rounds interleaved rounds of --repeats CUDA-event repeats of the forward, and of the forward and the backward,
   of kernels.attention at each pass.
3. The attention time of one training step (6 + 6 layers): the least time of the rounds, and the median time.

    python3 bench_attention_head64_tiles.py --code <dir of kernels.py> --out <file.jsonl>
"""
import argparse
import math
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_attention_head64 as BH    # noqa: E402

B = BH.B
TILES_64 = (64, 64, 8, 1)     # the 64 x 64 tiles with 8 warps and 1 stage (the faster stage count in the sweep)
DESIGNS = {"4x32": (4, 32, None), "8x32": (8, 32, None), "4x64": (4, 64, None), "8x64": (8, 64, None),
           "4x64 64x64 8w": (4, 64, (None, TILES_64, TILES_64)), "8x64 64x64 8w": (8, 64, (None, TILES_64, TILES_64)),
           "8x64 dq 64x32": (8, 64, (None, (64, 32, 4, 2), None))}   # (heads, head size, configs of fwd, dQ, dK/dV)
PAIRS = {"4x64": "4x32", "8x64": "8x32", "4x64 64x64 8w": "4x32", "8x64 64x64 8w": "8x32", "8x64 dq 64x32": "8x32"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batch", type=int, default=64, help="the rows N (the batch of [E])")
    p.add_argument("--tokens", type=int, default=2048, help="the patches of a window (32,768 / 16)")
    p.add_argument("--block", type=int, default=64, help="the longest forecast block in patches")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--check-rows", type=int, default=1, help="the rows of the check (the torch attention is dense)")
    p.add_argument("--memory-mib", type=int, default=4400, help="the most memory of the PyTorch allocator")
    return p.parse_args(argv)


def gpu_jobs():
    """The processes on the GPUs and their memory, from nvidia-smi."""
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()


def pool(masks, args, device):
    """{pass: [q, k, v, do]}: flat bf16 buffers for 8 heads of 64. Each design takes views of them."""
    g = torch.Generator(device=device).manual_seed(4)
    out = {}
    for name, (iv, skip, _, _) in masks.items():
        S = iv.start.shape[1]
        sizes = [args.batch * rows * 8 * 64 for rows in (S - skip, S, S, S - skip)]
        out[name] = [torch.randn(size, device=device, generator=g).bfloat16() for size in sizes]
    return out


def views(buffers, N, S, skip, heads, head):
    """(q, k, v, do) of a design: views of the first values of the buffers."""
    shapes = [(N, rows, heads, head) for rows in (S - skip, S, S, S - skip)]
    return tuple(b[:math.prod(shape)].view(shape) for b, shape in zip(buffers, shapes))


def calls(K, iv, x, configs):
    """{"fwd": fn, "step": fn}: the forward of kernels.attention, and its forward and backward, with the configs of
    the head size 64 (None: those of kernels.py)."""
    q, k, v, do = x
    leaf = [t.detach().requires_grad_(True) for t in (q, k, v)]

    def with_configs(fn):
        def run():
            old = BH.with_configs(K, 64, configs) if configs else None
            try:
                return fn()
            finally:
                if old:
                    BH.with_configs(K, 64, old)
        return run
    return {"fwd": with_configs(lambda: K.attention(q, k, v, *iv)),
            "step": with_configs(lambda: torch.autograd.grad(K.attention(*leaf, *iv), leaf, do))}


def training_step_ms(times, design, pick):
    """The attention time of one training step from the time ``pick`` of the rounds of each call: each pass with a
    backward adds its full step, and each pass with no backward (the teacher) adds its forward."""
    passes, backward = B.FORWARD_PASSES, B.BACKWARD_PASSES
    return sum(pick(times[(design, "step", p)]) * backward[p]
               + pick(times[(design, "fwd", p)]) * (passes[p] - backward[p]) for p in passes)


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels as K
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False         # the float32 products of the checks
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2 ** 20 / torch.cuda.get_device_properties(0).total_memory)
    masks = BH.step_masks(TB, args.batch, args.tokens, args.block, args.check_rows, device)
    B.write(args.out, {"phase": "setup", "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "triton": __import__("triton").__version__, "batch": args.batch, "tokens": args.tokens,
                       "block": args.block, "code": args.code, "rounds": args.rounds, "repeats": args.repeats,
                       "configs_64": [getattr(K, n) for n in BH.config_names(64)], "designs": DESIGNS,
                       "gpu_jobs": gpu_jobs()})
    for design, (heads, head, configs) in DESIGNS.items():
        if head == 64:
            ok, err32, ratio16 = BH.check(K, masks, heads, head, configs or [None] * 3, args.check_rows)
            B.write(args.out, {"phase": "check", "design": design, "check": ok, "err32": err32, "ratio16": ratio16})
    torch.cuda.empty_cache()
    buffers = pool(masks, args, device)
    fns = {}
    for design, (heads, head, configs) in DESIGNS.items():
        for name, (iv, skip, _, _) in masks.items():
            x = views(buffers[name], args.batch, iv.start.shape[1], skip, heads, head)
            fns.update({(design, kind, name): fn for kind, fn in calls(K, iv, x, configs).items()})
    for fn in fns.values():   # compile
        fn()
    times = {key: [] for key in fns}
    for r in range(args.rounds):
        for key, fn in fns.items():
            times[key].append(B.timed(fn, args.repeats))
        print(f"round {r + 1} of {args.rounds}", flush=True)
    report(args, times)
    B.write(args.out, {"phase": "memory", "max_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                       "max_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20, "gpu_jobs": gpu_jobs()})


def report(args, times):
    """The JSONL records of the times, and a table of the attention time of one training step."""
    median = lambda ms: sorted(ms)[len(ms) // 2]
    for (design, kind, name), ms in times.items():
        B.write(args.out, {"phase": "final", "design": design, "kind": kind, "pass": name, "ms": ms})
    least = {d: training_step_ms(times, d, min) for d in DESIGNS}
    middle = {d: training_step_ms(times, d, median) for d in DESIGNS}
    print("\n| design | least ms | median ms | least ratio to the same heads of 32 |\n|---|---|---|---|")
    for design in DESIGNS:
        ratio = least[design] / least[PAIRS[design]] if design in PAIRS else 1.0
        B.write(args.out, {"phase": "step", "design": design, "least_training_step_ms": least[design],
                           "median_training_step_ms": middle[design], "least_ratio": ratio})
        print(f"| {design} | {least[design]:.1f} | {middle[design]:.1f} | {ratio:.3f} |")


if __name__ == "__main__":
    main()
