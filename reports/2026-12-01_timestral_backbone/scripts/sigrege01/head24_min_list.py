"""The configs of the kernels of all heads on a shared GPU (cf#513): for each kernel, the configs of a JSON {kernel:
[configs]}. Each config first passes the check of bench_attention_head24.py, then gets the least time of 25 single
launches at each pass, weighted as a training step. Other processes on the GPU make the mean time of a launch wrong,
but a launch with no wait for them gives the least time: 2 rounds agree within a few %.

    python3 head24_min_list.py <code dir> <batch> '<json>'
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import kernels as K
import timestral_blocks as TB
import bench_attention_head24 as B

torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda")
N, lists = int(sys.argv[2]), json.loads(sys.argv[3])
masks = B.step_masks(TB, N, dev)
refs = B.references(TB, masks)
passes = {name: B.Pass(K, mask, iv, skip, 8, 24, N) for name, (mask, iv, skip) in masks.items()}
defaults = [K.HEADS_FWD, K.HEADS_DQ, K.HEADS_DKDV]


def least(fn, samples=25):
    fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(samples):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return min(out)


for kind, configs in lists.items():
    index = ("fwd", "dq", "dkdv").index(kind)
    results = []
    for config in map(tuple, configs):
        cfgs = [None, None, None]
        cfgs[index] = config
        try:
            ok, err32, ratio16 = B.check(K, refs, cfgs)
            if not ok:
                print(kind, config, "check failed", err32, ratio16, flush=True)
                continue
            full = [c or d for c, d in zip(cfgs, defaults)]
            times = {name: least(p.heads_calls(full)[kind]) for name, p in passes.items()}
            step = B.step_time(times, kind)
            res = B.resources(K, passes["two"], full)[kind]
            results.append((step, config, res))
            print(kind, config, f"step {step:.3f} ms", {k: round(v, 4) for k, v in times.items()}, "regs, spills, smem",
                  res, flush=True)
        except Exception as e:
            print(kind, config, type(e).__name__, str(e)[:90], flush=True)
    results.sort(key=lambda r: r[0])
    print(f"BEST {kind}:", [(round(r[0], 3), r[1], r[2]) for r in results[:5]], flush=True)
