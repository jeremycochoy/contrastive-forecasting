"""The speed of the time attention at 8 heads of 24 (width 192), cf#513: the kernels of all heads of kernels.py
(heads_forward, heads_dq, heads_dkdv) against the torch attention and the generic kernel at 5 heads of 64 (the kernel
of the runs at width 320). No training: random q, k and v at the shapes of a training step at window 8,192 (512
patches, forecast blocks of 1 to 64 patches, a quarter of the rows with left padding), with the interval masks of the 3
passes: the encoder ("context"), the forecaster ("two", 2 streams) and its last layer ("queries", the query tokens
only). The products are bf16, as in a training.

The designs: (a) one head in each program (G = 1), (b) the 8 heads in one program (G = 8), and groups of 2 or 4
heads. Each one has 32-wide tiles in the registers and the memory stride of 24. A 16 + 8 split of the output columns
needs Triton 3.5 or later: tl.dot of Triton 3.4 needs 16 output columns or more (min_dot_size of its NVIDIA backend).

1. --sweep: the tiles (BM, BN), num_warps and num_stages of each kernel and each G. A config first passes the check
   of tests/test_kernels.py against the float32 torch attention, on 8 rows of the masks. Its time is that of a
   training step: 12 forward passes of the encoder (6 of the student, 6 of the teacher), and 6 of the forecaster (5
   "two" and 1 "queries"). The backward: 6 of the encoder and 6 of the forecaster.
2. The configs of kernels.py, with the mask on the edge tiles only (HEADS_EDGES) and on each tile, the best config of
   each G, the torch attention and the generic kernel: the check, then 3 interleaved rounds of 100 CUDA-event repeats
   of the forward, dQ, dK/dV and the full step (the forward and the backward of kernels.attention). Also the RoPE of q
   and k (TB.rotate), eager and compiled: the most that a fusion of the RoPE in the kernel can save.

    python3 bench_attention_head24.py --code <dir of kernels.py> --out <file.jsonl> [--sweep] [--batch 256]
"""
import argparse
import itertools
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

H, D, WIDE_H, WIDE_D = 8, 24, 5, 64      # the heads of the runs at width 192, and those of the runs at width 320
T, BLOCK = 512, 64                         # the patches of a window of 8,192 values, the longest forecast block
FORWARD_PASSES = {"context": 12, "two": 5, "queries": 1}    # the passes of one training step
BACKWARD_PASSES = {"context": 6, "two": 5, "queries": 1}
CHECK_ROWS = 8


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batch", type=int, default=256, help="the rows N (the batch of the run: 256)")
    p.add_argument("--sweep", action="store_true", help="also search the configs (sweep_configs: about 450)")
    p.add_argument("--configs", help="with --sweep: a JSON file {kernel: [configs]} of the configs to search")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--memory-mib", type=int, help="the most memory of the process on the GPU (None: no limit)")
    return p.parse_args(argv)


def write(out, record):
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(out, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def step_masks(TB, N, device, seed=0):
    """{pass: (the dense mask [N, S, S], its Intervals, skip)} of the 3 passes of a training step."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(N, T, dtype=torch.bool)
    rows = torch.arange(0, N, 4)
    pad[rows] = torch.arange(T)[None] < torch.randint(0, T, (len(rows), 1), generator=g)
    valid = TB.key_validity(pad)
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, BLOCK, g)
    active = TB.reading_queries(anchor, active, valid)
    valid, anchor, active = valid.to(device), anchor.to(device), active.to(device)
    two = TB.dhf_mask(anchor, active, valid)
    iv_two = TB.intervals(valid, anchor, active)
    return {"context": (TB.context_mask(valid), TB.intervals(valid), 0), "two": (two, iv_two, 0),
            "queries": (two, iv_two, T)}


def rows_of(TB, mask, iv, n):
    """The first n rows of a dense mask and of its Intervals (reach stays an upper bound)."""
    return mask[:n], TB.Intervals(iv.start[:n], iv.first[:n], iv.c_end[:n], iv.reach, iv.n_ctx)


def inputs(N, S, skip, heads, head, dtype, device, seed=4):
    """(q, k, v, do): q and do [N, S - skip, heads, head], k and v [N, S, heads, head]."""
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(N, S, heads, head, generator=g) for _ in range(3))
    do = torch.randn(N, S - skip, heads, head, generator=g)
    return tuple(t.to(device, dtype) for t in (q[:, skip:], k, v, do))


def sdpa(q, k, v, mask, skip):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          attn_mask=mask[:, None, skip:]).transpose(1, 2)


def with_configs(kernels, configs, edges=None):
    """Set HEADS_FWD, HEADS_DQ and HEADS_DKDV of kernels (None: keep), and HEADS_EDGES (None: keep). -> the old values:
    with_configs(kernels, *old) sets them again."""
    names = ("HEADS_FWD", "HEADS_DQ", "HEADS_DKDV")
    old = ([getattr(kernels, n) for n in names], kernels.HEADS_EDGES)
    for n, c in zip(names, configs):
        if c is not None:
            setattr(kernels, n, tuple(c))
    if edges is not None:
        kernels.HEADS_EDGES = edges
    return old


def outputs(fn, q, k, v, do):
    """[the output, the gradients of q, k and v] of fn(q, k, v) in float32."""
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    out = fn(q, k, v)
    return [t.float() for t in (out, *torch.autograd.grad(out, (q, k, v), do))]


def rel(a, b):
    return float((a - b).norm() / b.norm())


def references(TB, masks):
    """{pass: (mask, Intervals, skip, the float32 inputs, the float32 torch outputs, the bf16 inputs, the bf16 torch
    outputs)} on CHECK_ROWS rows of each pass, for check."""
    refs = {}
    for name, (mask, iv, skip) in masks.items():
        mask, iv = rows_of(TB, mask, iv, CHECK_ROWS)
        torch_attn = lambda q, k, v: sdpa(q, k, v, mask, skip)
        full = inputs(CHECK_ROWS, mask.shape[-1], skip, H, D, torch.float32, mask.device)
        half = tuple(t.bfloat16() for t in full)
        refs[name] = (iv, full, outputs(torch_attn, *full), half, outputs(torch_attn, *half))
    return refs


def check(kernels, refs, configs):
    """The checks of tests/test_kernels.py (test_attention) on the references, with the configs set: in float32, each
    output and gradient to 5e-6 of the float32 torch attention. In bf16, at most 1.5 times the error of the bf16 torch
    attention. -> (passed, the worst float32 error, the worst ratio of the bf16 errors)."""
    old = with_configs(kernels, configs)
    worst32, worst16 = 0.0, 0.0
    try:
        for iv, full, exact, half, torch_half in refs.values():
            fused = lambda q, k, v: kernels.attention(q, k, v, *iv)
            worst32 = max([worst32] + [rel(a, b) for a, b in zip(outputs(fused, *full), exact)])
            worst16 = max([worst16] + [rel(a, c) / rel(b, c)
                                       for a, b, c in zip(outputs(fused, *half), torch_half, exact)])
    finally:
        with_configs(kernels, *old)
    return worst32 < 5e-6 and worst16 < 1.5, worst32, worst16


def timed(fn, repeats):
    """The mean time of fn in ms over ``repeats`` calls, with CUDA events, after 3 calls of warmup."""
    for _ in range(3):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


class Pass:
    """The tensors of one pass at the heads of a design: q, k, v, do, and o, lse, delta of the kernels."""

    def __init__(self, kernels, mask, iv, skip, heads, head, N):
        self.kernels, self.mask, self.iv, self.skip = kernels, mask, iv, skip
        self.q, self.k, self.v, self.do = inputs(N, mask.shape[-1], skip, heads, head, torch.bfloat16, mask.device)
        self.scale = head ** -0.5

    def heads_calls(self, configs):
        """{kernel: fn} of the kernels of all heads with configs (fwd, dq, dkdv)."""
        K, iv, (q, k, v, do), s = self.kernels, self.iv, (self.q, self.k, self.v, self.do), self.scale
        o, lse = K.heads_forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0])
        _, delta = K.heads_dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1])
        return {"fwd": lambda: K.heads_forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0]),
                "dq": lambda: K.heads_dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1]),
                "dkdv": lambda: K.heads_dkdv(q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse, do, delta,
                                             iv.n_ctx, s, configs[2])}

    def generic_calls(self):
        """{kernel: fn} of the generic kernel (_attn_fwd, _attn_dq, _attn_dkdv), as attention_op and
        attention_backward_op launch them."""
        K, iv, (q, k, v, do), s = self.kernels, self.iv, (self.q, self.k, self.v, self.do), self.scale
        (N, R, heads, head), S = q.shape, k.shape[1]
        o, lse = K.attention_op(q, k, v, *iv, s)
        (BM, BN), (KM, KN) = K.attention_tiles(q)
        delta = torch.empty_like(lse)

        def dq():
            out = torch.empty_like(q)
            K._attn_dq[(math.ceil(R / BM), N, heads)](q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, delta, out,
                                                      s, S - R, S, H=heads, D=head, BM=BM, BN=BN, num_warps=4)
        dq()

        def dkdv():
            dk, dv = torch.empty_like(k), torch.empty_like(v)
            K._attn_dkdv[(math.ceil(S / KN), N, heads)](q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse, do,
                                                        delta, dk, dv, s, S - R, iv.n_ctx, S, H=heads, D=head, BM=KM,
                                                        BN=KN, num_warps=4)
        return {"fwd": lambda: K.attention_op(q, k, v, *iv, s), "dq": dq, "dkdv": dkdv}

    def step(self, fn):
        """The forward and the backward of fn(q, k, v)."""
        q, k, v = (t.detach().requires_grad_(True) for t in (self.q, self.k, self.v))
        return lambda: torch.autograd.grad(fn(q, k, v), (q, k, v), self.do)

    def fused_step(self):
        return self.step(lambda q, k, v: self.kernels.attention(q, k, v, *self.iv))

    def torch_step(self):
        return self.step(lambda q, k, v: sdpa(q, k, v, self.mask, self.skip))

    def torch_forward(self):
        return lambda: sdpa(self.q, self.k, self.v, self.mask, self.skip)


def step_time(times, kernel):
    """The time of one training step of a kernel from its times of the 3 passes."""
    passes = FORWARD_PASSES if kernel == "fwd" else BACKWARD_PASSES
    return sum(times[name] * count for name, count in passes.items())


def sweep_configs(G):
    """The configs (BM, BN, G, num_warps, num_stages) of the sweep for G heads in a program. Each warp holds a part of
    the heads: no fewer warps than G / 2, no tile of 64 x 64 for 4 or 8 heads (the registers), and 8 warps on 16 tokens
    only with 8 heads."""
    tiles = ((16, 32), (32, 32), (64, 32), (32, 64), (64, 64))
    return [(bm, bn, G, w, s) for (bm, bn), w, s in itertools.product(tiles, (2, 4, 8), (1, 2, 3))
            if w >= G // 2 and not (bm == 16 and w == 8 and G < 8) and not (bm >= 64 and bn >= 64 and G >= 4)]


def resources(kernels, p, configs):
    """{kernel: (registers, spills, shared bytes)} of the kernels of all heads with configs, at the pass p."""
    K, iv, (q, k, v, do), s = kernels, p.iv, (p.q, p.k, p.v, p.do), p.scale
    (N, R, heads, head), S = q.shape, k.shape[1]
    o, lse = K.heads_forward(q, k, v, iv.start, iv.first, iv.c_end, s, configs[0])
    _, delta = K.heads_dq(q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, s, configs[1])
    out = {}
    for name, (BM, BN, G, w, st) in zip(("fwd", "dq", "dkdv"), configs):
        grid, G = K.heads_grid(S if name == "dkdv" else R, BN if name == "dkdv" else BM, N, heads, G)
        sizes = dict(H=heads, D=head, DP=K.HEADS_DP, G=G, BM=BM, BN=BN, EDGES=K.HEADS_EDGES, num_warps=w, num_stages=st)
        if name == "fwd":
            ck = K._heads_fwd[grid](q, k, v, iv.start, iv.first, iv.c_end, torch.empty_like(q), torch.empty_like(lse),
                                    s * K.LOG2E, S - R, S, NONE=K.NONE, **sizes)
        elif name == "dq":
            ck = K._heads_dq[grid](q, k, v, iv.start, iv.first, iv.c_end, o, lse, do, torch.empty_like(delta),
                                   torch.empty_like(q), s, s * K.LOG2E, S - R, S, **sizes)
        else:
            ck = K._heads_dkdv[grid](q, k, v, iv.start, iv.first, iv.c_end, iv.reach, lse, do, delta,
                                     torch.empty_like(k), torch.empty_like(v), s, s * K.LOG2E, S - R, iv.n_ctx, S,
                                     **sizes)
        out[name] = (ck.n_regs, ck.n_spills, ck.metadata.shared)
    return out


def sweep(kernels, refs, passes, args):
    """The best config of each kernel and each G (the least time of a training step). -> {G: [fwd, dq, dkdv]}. The
    configs: those of the file --configs, else sweep_configs."""
    best = {}
    defaults = (kernels.HEADS_FWD, kernels.HEADS_DQ, kernels.HEADS_DKDV)
    if args.configs:
        with open(args.configs) as f:
            listed = json.load(f)
    else:
        listed = {kernel: [c for G in (1, 2, 4, 8) for c in sweep_configs(G)] for kernel in ("fwd", "dq", "dkdv")}
    for index, kernel in enumerate(("fwd", "dq", "dkdv")):
        for config in map(tuple, listed[kernel]):
            G = config[2]
            configs = [None, None, None]
            configs[index] = config
            record = {"phase": "sweep", "kernel": kernel, "config": config}
            try:
                ok, err32, ratio16 = check(kernels, refs, configs)
                record.update(check=ok, err32=err32, ratio16=ratio16)
                if ok:
                    calls = {name: p.heads_calls([c or d for c, d in zip(configs, defaults)])[kernel]
                             for name, p in passes.items()}
                    times = {name: timed(fn, 30) for name, fn in calls.items()}
                    record.update(ms=times, step_ms=step_time(times, kernel))
                    if record["step_ms"] < best.get((G, kernel), (math.inf,))[0]:
                        best[(G, kernel)] = (record["step_ms"], config)
            except Exception as e:      # a config with no room in the registers or the shared memory
                record.update(error=f"{type(e).__name__}: {str(e)[:200]}")
            write(args.out, record)
    return {G: [best[(G, kernel)][1] for kernel in ("fwd", "dq", "dkdv")] for G in (1, 2, 4, 8)
            if all((G, kernel) in best for kernel in ("fwd", "dq", "dkdv"))}


def rope_calls(TB, N, device):
    """{name: fn} of the RoPE of q and k at the "two" pass (TB.rotate), forward and backward, eager and compiled."""
    rotary = TB.Rotary(D).to(device)
    cos, sin = rotary.tables(torch.arange(2 * T, device=device))
    q, k, _, do = inputs(N, 2 * T, 0, H, D, torch.bfloat16, device)
    q, k = q.requires_grad_(True), k.requires_grad_(True)
    both = lambda a, b: TB.rotate(a, cos, sin) + TB.rotate(b, cos, sin)
    compiled = torch.compile(both)
    return {"rope eager": lambda: torch.autograd.grad(both(q, k), (q, k), do),
            "rope compiled": lambda: torch.autograd.grad(compiled(q, k), (q, k), do)}


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False         # the float32 products of the checks
    device = torch.device("cuda")
    if args.memory_mib:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2 ** 20 / total)
    write(args.out, {"phase": "setup", "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                     "triton": __import__("triton").__version__, "batch": args.batch, "code": args.code,
                     "configs": [kernels.HEADS_FWD, kernels.HEADS_DQ, kernels.HEADS_DKDV]})
    masks = step_masks(TB, args.batch, device)
    passes = {name: Pass(kernels, mask, iv, skip, H, D, args.batch) for name, (mask, iv, skip) in masks.items()}
    refs = references(TB, masks)
    configs = [kernels.HEADS_FWD, kernels.HEADS_DQ, kernels.HEADS_DKDV]
    designs = {"kernels.py": (configs, True), "kernels.py, each tile masked": (configs, False)}   # (configs, edges)
    if args.sweep:
        designs.update({f"G={G}": (c, True) for G, c in sweep(kernels, refs, passes, args).items()})
    for name, (configs, edges) in designs.items():
        old = with_configs(kernels, configs, edges)
        try:
            ok, err32, ratio16 = check(kernels, refs, configs)
            used = resources(kernels, passes["two"], configs)
        finally:
            with_configs(kernels, *old)
        write(args.out, {"phase": "check", "design": name, "configs": configs, "edges": edges, "check": ok,
                         "err32": err32, "ratio16": ratio16, "registers, spills, shared": used})
    wide = {name: Pass(kernels, mask, iv, skip, WIDE_H, WIDE_D, args.batch) for name, (mask, iv, skip) in masks.items()}
    calls = {}     # (design, kernel, pass) -> ((configs, edges) of a design of the kernels of all heads, or None, fn)
    for p_name, p in passes.items():
        for name, setup in designs.items():
            old = with_configs(kernels, *setup)
            try:
                for kernel, fn in p.heads_calls(setup[0]).items():
                    calls[(name, kernel, p_name)] = (setup, fn)
                calls[(name, "step", p_name)] = (setup, p.fused_step())
            finally:
                with_configs(kernels, *old)
        for kernel, fn in wide[p_name].generic_calls().items():
            calls[("generic 5x64", kernel, p_name)] = (None, fn)
        calls[("generic 5x64", "step", p_name)] = (None, wide[p_name].fused_step())
        calls[("torch", "fwd", p_name)] = (None, p.torch_forward())
        calls[("torch", "step", p_name)] = (None, p.torch_step())
    for name, fn in rope_calls(TB, args.batch, device).items():
        calls[(name, "step", "two")] = (None, fn)
    times = {key: [] for key in calls}
    for round_ in range(args.rounds):
        for key, (setup, fn) in calls.items():
            old = with_configs(kernels, *setup) if setup else None
            try:
                times[key].append(timed(fn, args.repeats))
            finally:
                if old:
                    with_configs(kernels, *old)
    for (design, kernel, p_name), ms in times.items():
        write(args.out, {"phase": "final", "design": design, "kernel": kernel, "pass": p_name, "ms": ms,
                         "median_ms": sorted(ms)[len(ms) // 2]})
    print("\nThe median ms of each kernel (the 3 passes), and of the attention of one training step:")
    for design in dict.fromkeys(key[0] for key in times):
        row = []
        for kernel in ("fwd", "dq", "dkdv", "step"):
            per_pass = {p: sorted(times[(design, kernel, p)])[args.rounds // 2] for p in masks
                        if (design, kernel, p) in times}
            row.append(" ".join(f"{p}={ms:.3f}" for p, ms in per_pass.items()))
            if kernel == "step" and len(per_pass) == 3:
                fwd = {p: sorted(times[(design, "fwd", p)])[args.rounds // 2] for p in masks}
                total = sum(per_pass[p] * BACKWARD_PASSES[p] for p in masks) + sum(
                    fwd[p] * (FORWARD_PASSES[p] - BACKWARD_PASSES[p]) for p in masks)
                row.append(f"training step {total:.2f} ms")
        print(f"{design:28s} | " + " | ".join(row))


if __name__ == "__main__":
    main()
