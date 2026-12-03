"""The speed and the numbers of the fused kernels of kernels.py against their twins in loss.py (#513, implement brief
round 7): the series negatives (series_lse against loss.xs_lse) and the sums of SIGReg (ecf against the chunks of
loss.sigreg), forward and backward, at the sizes of the run (T = 256 patches, width 320) for some batch sizes.

    CUDA_VISIBLE_DEVICES=0 python3 bench_kernels.py --code <code folder> --rows 32,64,128,256
"""
import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def timed(fn, reps=5):
    """The median ms of fn() (forward and backward), after 2 calls of warmup."""
    for _ in range(2):
        fn()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def series_case(L, K, B, T=256, C=1, H=320, tau=1.0):
    torch.manual_seed(0)
    h = F.normalize(torch.randn(B, T, C, H, device="cuda"), dim=-1)
    key = F.normalize(torch.randn(B, T, C, H, device="cuda"), dim=-1)
    pad = torch.zeros(B, T, C, dtype=torch.bool, device="cuda")
    pad[: B // 3, : T // 5] = True
    w = torch.randn(B, T - 1, C, device="cuda")
    out = {}
    for name, fn in (("loss.py", L.xs_lse), ("kernel", K.series_lse)):
        L.KERNELS = "torch" if name == "loss.py" else "fused"   # loss.xs_lse runs the kernel by default
        a = h[:, :-1].clone().requires_grad_(True)

        def run():
            a.grad = None
            (fn(a, key, pad, tau) * w).sum().backward()
        ms = timed(run)
        a.grad = None
        lse = fn(a, key, pad, tau)
        (lse * w).sum().backward()
        out[name] = (ms, lse.detach(), a.grad.detach(), torch.cuda.max_memory_allocated() / 2 ** 20)
        torch.cuda.reset_peak_memory_stats()
    (t0, l0, g0, m0), (t1, l1, g1, m1) = out["loss.py"], out["kernel"]
    print(f"series negatives, {B} rows: loss.py {t0:.1f} ms ({m0:.0f} MiB), kernel {t1:.1f} ms ({m1:.0f} MiB), "
          f"speed x{t0 / t1:.1f}. Largest difference: lse {float((l1 - l0).abs().max()):.2e}, "
          f"gradient {float((g1 - g0).abs().max()):.2e} (largest gradient {float(g0.abs().max()):.2e})", flush=True)


def ecf_case(K, B, T=256, M=1024, knots=17):
    torch.manual_seed(0)
    N, W = B * T, 6.0 * math.sqrt(320)
    s0 = torch.randn(M, N, device="cuda") / math.sqrt(320)
    omega = torch.linspace(-W, W, knots, device="cuda")
    g_re, g_im = torch.randn(M, knots, device="cuda"), torch.randn(M, knots, device="cuda")

    def chunks(s):   # the chunks of loss.sigreg
        def phi(s_chunk, omega):
            ws = s_chunk.unsqueeze(-1) * omega
            return torch.cos(ws).sum(dim=1), torch.sin(ws).sum(dim=1)
        re, im = s.new_zeros(M, knots), s.new_zeros(M, knots)
        for start in range(0, N, 2048):
            r, i = checkpoint(phi, s[:, start:start + 2048], omega, use_reentrant=False)
            re, im = re + r, im + i
        return re, im
    out = {}
    for name, fn in (("loss.py", chunks), ("kernel", lambda s: K.ecf(s, omega))):
        s = s0.clone().requires_grad_(True)

        def run():
            s.grad = None
            re, im = fn(s)
            ((re * g_re).sum() + (im * g_im).sum()).backward()
        ms = timed(run)
        s.grad = None
        re, im = fn(s)
        ((re * g_re).sum() + (im * g_im).sum()).backward()
        out[name] = (ms, re.detach(), im.detach(), s.grad.detach())
    (t0, r0, i0, g0), (t1, r1, i1, g1) = out["loss.py"], out["kernel"]
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
    print(f"SIGReg sums, {N} latents: loss.py {t0:.1f} ms, kernel {t1:.1f} ms, speed x{t0 / t1:.1f}. Largest "
          f"difference over the largest value: cos sums {rel(r1, r0):.2e}, sin sums {rel(i1, i0):.2e}, "
          f"gradient {rel(g1, g0):.2e}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True)
    p.add_argument("--rows", default="32,64,128,256")
    p.add_argument("--parts", default="series,ecf")
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import kernels as K
    import loss as L
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for B in map(int, args.rows.split(",")):
        if "series" in args.parts:
            series_case(L, K, B)
        if "ecf" in args.parts:
            ecf_case(K, B)


if __name__ == "__main__":
    main()
