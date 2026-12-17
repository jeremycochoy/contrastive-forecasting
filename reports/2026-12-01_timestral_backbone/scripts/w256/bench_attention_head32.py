"""The speed of the time attention at 8 heads of 32 (width 256) against 8 heads of 24 (width 192), cf#513.

The benchmark uses the shapes of a training step at window 32,768 and patch 32 (1,024 patches, forecast blocks of 1
to 32 patches, batch 64). A quarter of the rows have left padding, and the products are bf16. The 3 passes and their counts in a step of 6 + 6 layers are
those of bench_attention_head24.py (scripts/sigrege01). The designs:
- "all heads 8x32": the kernels of all heads (heads_forward, heads_dq, heads_dkdv), the path of head size 32 now.
- "all heads 8x24": the same kernels at 8 heads of 24, the path of the runs at width 192.
- "one head 8x32": the kernels of one head (_attn_fwd, _attn_dq, _attn_dkdv), the path of head size 32 before.
- "torch 8x32": scaled_dot_product_attention with the dense mask.
First, the script runs the check of tests/test_kernels.py for each design with the kernels of all heads. Then it
measures the time of each kernel and of the full step (the forward and the backward of kernels.attention) in 3
interleaved rounds of 100 CUDA-event repeats.

    python3 bench_attention_head32.py --code <dir of kernels.py> --out <file.jsonl> [--batch 64] [--tokens 1024]
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sigrege01"))
import bench_attention_head24 as B    # noqa: E402

DESIGNS = {"all heads 8x32": (8, 32), "all heads 8x24": (8, 24), "one head 8x32": (8, 32), "torch 8x32": (8, 32)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batch", type=int, default=64, help="the rows N (the batch of the run at window 32,768)")
    p.add_argument("--tokens", type=int, default=1024, help="the patches of a window (32,768 / 32)")
    p.add_argument("--block", type=int, default=32, help="the longest forecast block in patches")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    return p.parse_args(argv)


def one_head_calls(K, p):
    """{kernel: fn} of the kernels of one head at the pass p, launched as attention_op launched them for a head size
    out of HEADS_SIZES."""
    iv, (q, k, v, do), s = p.iv, (p.q, p.k, p.v, p.do), p.scale
    (N, R, heads, head), S = q.shape, k.shape[1]
    (BM, BN), (KM, KN) = K.attention_tiles(q)
    o, lse = torch.empty_like(q), torch.empty((N, R, heads), device=q.device)
    fwd = lambda: K._attn_fwd[(math.ceil(R / BM), N, heads)](q, k, v, iv.start, iv.first, iv.c_end, o, lse, s, S - R,
                                                              S, NONE=K.NONE, H=heads, D=head, BM=BM, BN=BN,
                                                              num_warps=4)
    fwd()
    delta, dq, dk, dv = torch.empty_like(lse), torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dq_fn = lambda: K._attn_dq[(math.ceil(R / BM), N, heads)](q, k, v, iv.start, iv.first, iv.c_end, o, lse, do,
                                                               delta, dq, s, S - R, S, H=heads, D=head, BM=BM, BN=BN,
                                                               num_warps=4)
    dq_fn()
    dkdv = lambda: K._attn_dkdv[(math.ceil(S / KN), N, heads)](q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse,
                                                                do, delta, dk, dv, s, S - R, iv.n_ctx, S, H=heads,
                                                                D=head, BM=KM, BN=KN, num_warps=4)
    return {"fwd": fwd, "dq": dq_fn, "dkdv": dkdv}


def design_calls(K, p, design):
    """{kernel: fn} of a design at the pass p: fwd, dq, dkdv (if the design has them) and step."""
    configs = [K.HEADS_FWD, K.HEADS_DQ, K.HEADS_DKDV]
    if design.startswith("all heads"):
        return {**p.heads_calls(configs), "step": p.fused_step()}
    if design.startswith("one head"):
        return {**one_head_calls(K, p), "step": one_head_step(K, p)}
    return {"fwd": p.torch_forward(), "step": p.torch_step()}


def one_head_step(K, p):
    """The forward and the backward of kernels.attention with HEADS_SIZES empty: the kernels of one head."""
    step = p.fused_step()

    def run():
        saved, K.HEADS_SIZES = K.HEADS_SIZES, ()
        try:
            return step()
        finally:
            K.HEADS_SIZES = saved
    return run


def checks(K, TB, masks, out):
    """The check of bench_attention_head24.check at 8 heads of 32 and of 24 (the kernels of all heads)."""
    for heads, head in ((8, 32), (8, 24)):
        B.H, B.D = heads, head
        ok, err32, ratio16 = B.check(K, B.references(TB, masks), [K.HEADS_FWD, K.HEADS_DQ, K.HEADS_DKDV])
        B.write(out, {"phase": "check", "heads": heads, "head": head, "check": ok, "err32": err32,
                      "ratio16": ratio16})


def all_calls(K, masks, batch):
    """{(design, kernel, pass): fn} of all designs at all passes."""
    calls = {}
    for design, (heads, head) in DESIGNS.items():
        for name, (mask, iv, skip) in masks.items():
            p = B.Pass(K, mask, iv, skip, heads, head, batch)
            for kernel, fn in design_calls(K, p, design).items():
                calls[(design, kernel, name)] = fn
    return calls


def training_step_ms(times, design, rounds):
    """The attention time of one training step of 6 + 6 layers. Each pass with a backward adds its full step, and each
    pass with no backward (the teacher) adds its forward."""
    med = lambda kernel, p: sorted(times[(design, kernel, p)])[rounds // 2]
    passes = B.FORWARD_PASSES
    return sum(med("step", p) * B.BACKWARD_PASSES[p] + med("fwd", p) * (passes[p] - B.BACKWARD_PASSES[p])
               for p in passes)


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels as K
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    B.T, B.BLOCK = args.tokens, args.block
    B.write(args.out, {"phase": "setup", "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "triton": __import__("triton").__version__, "batch": args.batch, "tokens": args.tokens,
                       "block": args.block, "code": args.code, "heads_sizes": list(K.HEADS_SIZES),
                       "configs": [K.HEADS_FWD, K.HEADS_DQ, K.HEADS_DKDV]})
    masks = B.step_masks(TB, args.batch, device)
    checks(K, TB, masks, args.out)
    calls = all_calls(K, masks, args.batch)
    times = {key: [] for key in calls}
    for _ in range(args.rounds):
        for key, fn in calls.items():
            times[key].append(B.timed(fn, args.repeats))
    report(args, times, masks)


def report(args, times, masks):
    """The JSONL records of the median times, and a table. The table gives the median ms of each kernel and pass, and
    the attention time of one training step of each design."""
    for (design, kernel, name), ms in times.items():
        B.write(args.out, {"phase": "final", "design": design, "kernel": kernel, "pass": name, "ms": ms,
                           "median_ms": sorted(ms)[args.rounds // 2]})
    print("\nThe median ms of each kernel at the 3 passes, and the attention of one training step (6 + 6 layers):")
    for design in DESIGNS:
        row = [" ".join(f"{p}={sorted(times[(design, kernel, p)])[args.rounds // 2]:.3f}" for p in masks)
               for kernel in ("fwd", "dq", "dkdv", "step") if (design, kernel, "two") in times]
        total = training_step_ms(times, design, args.rounds)
        B.write(args.out, {"phase": "step", "design": design, "training_step_ms": total})
        print(f"{design:16s} | " + " | ".join(row) + f" | training step {total:.2f} ms")


if __name__ == "__main__":
    main()
