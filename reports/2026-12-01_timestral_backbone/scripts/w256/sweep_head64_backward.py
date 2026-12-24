"""A sweep of the backward kernels at head size 64 with larger tiles and other layouts, cf#513 (round 3).

The shapes are those of bench_attention_head64.py: a training step of run [E] at 8 heads of 64 (window 32,768 at
patch 16, forecast blocks of 1 to 64 patches, batch 64, bf16). The candidates (BM, BN, num_warps, num_stages):
- "dq": _head64_dq of kernels.py.
- "dkdv": _head64_dkdv of kernels.py.
- "dkdv dv-first": _dkdv below, the loop of _head64_dkdv with dV before dK. The value p then has a shorter
  life.
- "dkdv 2 passes": _dkdv below, first for dV only, then for dK only. Each pass holds one accumulator.
For each candidate, the script gives the registers, the spills and the shared memory of the compiled kernel, and the
relative error of its gradients against the configs of kernels.py (4 rows of the pass "two"). Then each round times each candidate at the 3 passes (10
CUDA-event repeats). Thus another job on the GPU slows each candidate about equally. The time of a candidate is that of
the kernel in a training step: the sum of its passes, each times its count of backward passes.

    python3 sweep_head64_backward.py --code <dir of kernels.py> --out <file.jsonl>
"""
import argparse
import os
import sys

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_attention_head64 as BH    # noqa: E402

B = BH.B
DQ = [(32, 32, 4, 3), (64, 64, 8, 1), (64, 64, 8, 2), (64, 64, 4, 1), (64, 64, 4, 2), (128, 64, 8, 1), (128, 64, 8, 2),
      (128, 32, 8, 2), (128, 32, 8, 1), (64, 32, 4, 2)]
DKDV = [(32, 32, 4, 2), (64, 64, 8, 1), (64, 64, 8, 2), (64, 64, 4, 1)]
DV_FIRST = [(32, 32, 4, 2), (64, 64, 8, 1), (64, 64, 8, 2), (64, 64, 4, 1), (64, 32, 4, 2), (32, 128, 8, 1),
            (64, 128, 8, 1), (32, 64, 4, 2)]
TWO_PASSES = [((64, 64, 8, 1), (64, 64, 8, 1)), ((64, 64, 4, 2), (64, 64, 4, 1)), ((64, 64, 8, 2), (64, 64, 8, 1)),
              ((64, 128, 8, 1), (64, 128, 8, 1)), ((32, 128, 8, 1), (32, 128, 8, 1)), ((32, 32, 4, 2), (32, 32, 4, 2)),
              ((64, 32, 4, 2), (64, 32, 4, 2))]   # (the config of the dV pass, the config of the dK pass)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--memory-mib", type=int, default=4400, help="the most memory of the PyTorch allocator")
    p.add_argument("--compile-only", action="store_true", help="only the registers, the spills and the errors")
    return p.parse_args(argv)


_tile = _interval = None   # the helpers of kernels.py: main sets them before the first call of _dkdv


@triton.jit
def _dkdv(Q, K_, V, START, FIRST, C_END, REACH, LSE, DO, DELTA, DK, DV, scale, c, skip, T, S, H: tl.constexpr,
          D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EDGES: tl.constexpr, DO_DK: tl.constexpr,
          DO_DV: tl.constexpr):
    """_head64_dkdv of kernels.py with dV before dK in the loop. DO_DK and DO_DV select the gradients."""
    n, h, j0 = tl.program_id(1), tl.program_id(2), tl.program_id(0) * BN
    j = j0 + tl.arange(0, BN)
    ok, key = j < S, (n * S + j) * H + h
    k = _tile(K_, key, ok, D)
    v = _tile(V, key, ok, D)
    dk, dv = tl.zeros([BN, D], tl.float32), tl.zeros([BN, D], tl.float32)
    padding = j0 + BN <= tl.load(FIRST + n)
    context_end = tl.where(padding, j0 + BN, tl.where(j0 + BN <= T, T, S))
    for own in tl.static_range(2):
        if own:
            i_from = tl.maximum(j0, skip)
            i_to = tl.minimum(tl.where(j0 < T, context_end, j0 + BN + tl.load(REACH) - 1), S)
        else:
            i_from = tl.where(padding, S, T + j0)
            i_to = S
        for i0 in range(i_from, i_to, BM):
            i = i0 + tl.arange(0, BM)
            i_ok = i < S
            at = (n * (S - skip) + i - skip) * H + h
            lo, hi = _interval(START, FIRST, C_END, n, i, i_ok, S, own)
            q = _tile(Q, at, i_ok, D)
            lse = tl.load(LSE + at, mask=i_ok, other=0.0)
            s = tl.dot(k, tl.trans(q), out_dtype=tl.float32, input_precision="ieee") * c
            p = tl.exp2(s - lse[None, :])
            if (j0 < tl.max(lo)) | (j0 + BN > tl.min(hi)) | (not EDGES):
                p = tl.where((j[:, None] >= lo[None, :]) & (j[:, None] < hi[None, :]), p, 0.0)
            do = _tile(DO, at, i_ok, D)
            if DO_DV:
                dv += tl.dot(p.to(do.dtype), do, out_dtype=tl.float32, input_precision="ieee")
            if DO_DK:
                delta = tl.load(DELTA + at, mask=i_ok, other=0.0)
                dp = tl.dot(v, tl.trans(do), out_dtype=tl.float32, input_precision="ieee")
                ds = p * (dp - delta[None, :])
                dk += tl.dot(ds.to(q.dtype), q, out_dtype=tl.float32, input_precision="ieee")
    place = (key * D)[:, None] + tl.arange(0, D)[None, :]
    if DO_DK:
        tl.store(DK + place, (dk * scale).to(DK.type.element_ty), mask=ok[:, None])
    if DO_DV:
        tl.store(DV + place, dv.to(DV.type.element_ty), mask=ok[:, None])


class Pass:
    """The bf16 inputs of one pass at 8 heads of 64, with o, lse and delta of kernels.py."""

    def __init__(self, K, iv, skip, S, N, device):
        g = torch.Generator(device=device).manual_seed(4)
        shapes = [(N, rows, 8, 64) for rows in (S - skip, S, S, S - skip)]
        self.K, self.iv, self.scale = K, iv, 64 ** -0.5
        self.q, self.k, self.v, self.do = (torch.randn(s, device=device, generator=g).bfloat16() for s in shapes)
        self.o, self.lse = K.head64_forward(self.q, self.k, self.v, iv.start, iv.first, iv.c_end, self.scale)
        self.delta = self.dq(None)[1]

    def dq(self, config):
        iv = self.iv
        return self.K.head64_dq(self.q, self.k, self.v, iv.start, iv.first, iv.c_end, self.o, self.lse, self.do,
                                self.scale, config)

    def dkdv(self, config):
        iv = self.iv
        return self.K.head64_dkdv(self.q, self.k, self.v, iv.start, iv.first, iv.c_end, iv.reach, self.lse, self.do,
                                  self.delta, iv.n_ctx, self.scale, config)

    def compiled(self, name, config):
        """(the gradients, [the compiled kernel]) of _head64_dq (name "dq") or _head64_dkdv of kernels.py."""
        (N, R, H, D), S, iv, s, K = self.q.shape, self.k.shape[1], self.iv, self.scale, self.K
        BM, BN, warps, stages = config
        sizes = dict(H=H, D=D, BM=BM, BN=BN, EDGES=K.HEADS_EDGES, num_warps=warps, num_stages=stages)
        if name == "dq":
            dq, delta = torch.empty_like(self.q), torch.empty_like(self.lse)
            c = K._head64_dq[((R + BM - 1) // BM, N, H)](self.q, self.k, self.v, iv.start, iv.first, iv.c_end, self.o,
                                                         self.lse, self.do, delta, dq, s, s * K.LOG2E, S - R, S, **sizes)
            return (dq,), [c]
        dk, dv = torch.empty_like(self.k), torch.empty_like(self.v)
        c = K._head64_dkdv[((S + BN - 1) // BN, N, H)](self.q, self.k, self.v, iv.start, iv.first, iv.c_end, iv.reach,
                                                       self.lse, self.do, self.delta, dk, dv, s, s * K.LOG2E, S - R,
                                                       iv.n_ctx, S, **sizes)
        return (dk, dv), [c]

    def variant(self, kernel, config, dk=True, dv=True, out=None):
        """(dk, dv, the compiled kernel) of _dkdv with these gradients. ``out``: the tensors of the results."""
        (N, R, H, D), S, iv, s = self.q.shape, self.k.shape[1], self.iv, self.scale
        out = out or (torch.empty_like(self.k), torch.empty_like(self.v))
        BM, BN, warps, stages = config
        compiled = kernel[((S + BN - 1) // BN, N, H)](
            self.q, self.k, self.v, iv.start, iv.first, iv.c_end, iv.reach, self.lse, self.do, self.delta, *out, s,
            s * self.K.LOG2E, S - R, iv.n_ctx, S, H=H, D=D, BM=BM, BN=BN, EDGES=self.K.HEADS_EDGES, DO_DK=dk,
            DO_DV=dv, num_warps=warps, num_stages=stages)
        return (*out, compiled)


def candidates(K, kernel, passes):
    """{(kernel, layout, config): {pass: fn}}, and {(kernel, layout, config): the function of one pass that gives
    (the gradients, [the compiled kernels])}."""
    calls, probes = {}, {}
    for config in DQ:
        calls[("dq", "kernels.py", config)] = {n: (lambda p=p, c=config: p.dq(c)) for n, p in passes.items()}
        probes[("dq", "kernels.py", config)] = lambda p, c=config: p.compiled("dq", c)
    for config in DKDV:
        calls[("dkdv", "kernels.py", config)] = {n: (lambda p=p, c=config: p.dkdv(c)) for n, p in passes.items()}
        probes[("dkdv", "kernels.py", config)] = lambda p, c=config: p.compiled("dkdv", c)
    for config in DV_FIRST:
        key = ("dkdv", "dv-first", config)
        calls[key] = {n: (lambda p=p, c=config: p.variant(kernel, c)) for n, p in passes.items()}
        probes[key] = lambda p, c=config: (lambda r: (r[:2], [r[2]]))(p.variant(kernel, c))
    for c_dv, c_dk in TWO_PASSES:
        key = ("dkdv", "2 passes", (c_dv, c_dk))

        def both(p, c_dv=c_dv, c_dk=c_dk):
            dk, dv, first = p.variant(kernel, c_dv, dk=False)
            return (dk, dv), [first, p.variant(kernel, c_dk, dv=False, out=(dk, dv))[2]]
        calls[key] = {n: (lambda p=p, f=both: f(p)) for n, p in passes.items()}
        probes[key] = both
    return calls, probes


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels as K
    import timestral_blocks as TB
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2 ** 20 / torch.cuda.get_device_properties(0).total_memory)
    masks = BH.step_masks(TB, 64, 2048, 64, 1, device)
    passes = {name: Pass(K, iv, skip, iv.start.shape[1], 64, device) for name, (iv, skip, _, _) in masks.items()}
    global _tile, _interval
    _tile, _interval = K._tile, K._interval
    calls, probes = candidates(K, _dkdv, passes)
    two = passes["two"]
    reference = {"dq": [two.dq(None)[0][:4].float()], "dkdv": [t[:4].float() for t in two.dkdv(None)]}
    for key, probe in probes.items():
        grads, compiled = probe(two)
        B.write(args.out, {"phase": "compile", "kernel": key[0], "layout": key[1], "config": key[2],
                           "registers": [c.n_regs for c in compiled], "spills": [c.n_spills for c in compiled],
                           "shared": [c.metadata.shared for c in compiled],
                           "rel_err": [B.rel(a[:4].float(), b) for a, b in zip(grads, reference[key[0]])]})
        del grads, compiled
    if args.compile_only:
        return
    for fns in calls.values():   # compile
        for fn in fns.values():
            fn()
    times = {key: [] for key in calls}
    for r in range(args.rounds):
        for key, fns in calls.items():
            times[key].append(B.step_time({n: B.timed(fn, 10) for n, fn in fns.items()}, "dq"))
        print(f"round {r + 1} of {args.rounds}", flush=True)
    median = lambda ms: sorted(ms)[len(ms) // 2]
    for key, ms in sorted(times.items(), key=lambda item: (item[0][0], min(item[1]))):
        B.write(args.out, {"phase": "sweep", "kernel": key[0], "layout": key[1], "config": key[2], "ms": ms,
                           "least_step_ms": min(ms), "median_step_ms": median(ms)})
    B.write(args.out, {"phase": "memory", "max_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20})


if __name__ == "__main__":
    main()
