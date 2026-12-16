"""The least time of 25 single launches of the generic kernel at 5 heads of 64 (fwd, dq, dkdv) on a shared GPU,
weighted as a training step (cf#513, as head24_min_list.py).

    python3 head24_min_generic.py <code dir> <batch>
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import kernels as K
import timestral_blocks as TB
import bench_attention_head24 as B

dev = torch.device("cuda")
N = int(sys.argv[2])
masks = B.step_masks(TB, N, dev)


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


times = {kind: {} for kind in ("fwd", "dq", "dkdv")}
for name, (mask, iv, skip) in masks.items():
    calls = B.Pass(K, mask, iv, skip, 5, 64, N).generic_calls()
    for kind in times:
        times[kind][name] = least(calls[kind])
for kind, t in times.items():
    print("generic 5x64", kind, f"step {B.step_time(t, kind):.3f} ms", {k: round(v, 4) for k, v in t.items()},
          flush=True)
