"""The rounding modes of gpu_dots.py against the GPU (#513, speed round 3). On the latents of collapse_precision.py: the
relative errors of L_rep (the series family) and of its gradient against float64, with the float16 kernel of the new
code and the TF32 kernel of the old code, in the interpreter of Triton. The GPU values come from the tables of round 2
(results/speed2/collapse/new.txt and old.txt, an RTX 4090). Each cell gives the error in the interpreter and its ratio
to the GPU error. The last lines give the geometric mean of the ratios and their range for each mode.

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 calibrate_dots.py --code <the repository> \
        --old <the code of a83d6312> --tables <results/speed2/collapse> > calibration.txt
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import gpu_dots

B, T, C = 6, 33, 1
# (the name, the arguments of gpu_dots.emulate) of each mode. TF32 changes the old kernel only, float16 the new one.
FLOAT16_MODES = [("interpreter", (None, 0)), ("16, nearest", (None, 16)), ("8, nearest", (None, 8)),
                 ("16, zero", (None, 16, "zero"))]
TF32_MODES = [("interpreter", (None, 0)), ("truncate", ("truncate", 0)), ("nearest", ("nearest", 0))]


def latents(H, spread, opposite, seed=0):
    """The latents of collapse_precision.py: (h, the teacher key, the padding) in float64."""
    g = torch.Generator().manual_seed(seed)
    u = F.normalize(torch.randn(H, generator=g, dtype=torch.float64), dim=0)
    side = torch.ones(B, 1, 1, 1, dtype=torch.float64)
    side[1::2] = -1.0 if opposite else 1.0
    near = lambda: F.normalize(side * u + spread * torch.randn(B, T, C, H, generator=g, dtype=torch.float64) / H ** 0.5,
                               dim=-1)
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :T // 3], pad[2] = True, True
    return near(), near(), pad


def gpu_table(path):
    """{(H, spread, opposite, tau): (the error of the value, of the gradient)} of the kernel column of a table."""
    out = {}
    for line in Path(path).read_text().splitlines():
        cells = line.split("|")
        head = cells[0].split()
        if len(cells) == 4 and len(head) == 4 and head[0].isdigit():
            out[int(head[0]), float(head[1]), int(head[2]), float(head[3])] = tuple(map(float, cells[1].split()))
    return out


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def errors(L, series, h, key, pad, tau):
    """(the relative error of L_rep, of its gradient) with ``series`` as the series family, against float64."""
    xs_lse, out = L.xs_lse, []
    for dtype, fn in ((torch.float64, xs_lse), (torch.float32, series)):
        L.xs_lse = fn
        x = h.detach().to(dtype).clone().requires_grad_(True)
        value = L.rep_loss(x, key.to(dtype), pad, tau, negatives=("series",))
        value.backward()
        out.append((value.item(), x.grad.double()))
    L.xs_lse = xs_lse
    (v64, g64), (v, g) = out
    return abs(v / v64 - 1), float((g - g64).norm() / g64.norm())


def table(title, modes, series, gpu, L):
    """The lines of one kernel: each case, then the geometric mean and the range of the ratios of each mode."""
    lines, ratios = [title, f"{'H':>4} {'spread':>6} {'opp':>3} {'tau':>4} | {'GPU':>17} | "
                     + " | ".join(f"{name:>25}" for name, _ in modes)], {name: ([], []) for name, _ in modes}
    for (H, spread, opposite, tau), (v_gpu, g_gpu) in gpu.items():
        h, key, pad = latents(H, spread, opposite)
        cells = []
        for name, args in modes:
            gpu_dots.emulate(*args)
            v, g = errors(L, series, h, key, pad, tau)
            ratios[name][0].append(v / v_gpu)
            ratios[name][1].append(g / g_gpu)
            cells.append(f"{v:8.1e} {g:8.1e} x{g / g_gpu:5.2f}")
        lines.append(f"{H:>4} {spread:>6} {opposite:>3} {tau:>4} | {v_gpu:8.1e} {g_gpu:8.1e} | " + " | ".join(cells))
    for name, (value, grad) in ratios.items():
        mean = lambda r: math.exp(sum(map(math.log, r)) / len(r))
        lines.append(f"  {name}: the gradient error / GPU: geometric mean {mean(grad):.2f}, from {min(grad):.2f} to "
                     f"{max(grad):.2f}. The value error / GPU: geometric mean {mean(value):.2g}")
    gpu_dots.emulate(None, 0)
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", type=Path, required=True, help="the repository: loss.py and kernels.py of the new code")
    p.add_argument("--old", type=Path, required=True, help="a folder with kernels.py of a83d6312 (TF32 products)")
    p.add_argument("--tables", type=Path, required=True, help="results/speed2/collapse of round 2")
    args = p.parse_args()
    sys.path.insert(0, str(args.code))
    import kernels
    import loss as L
    old = load(args.old / "kernels.py", "old_kernels")
    print("The error of L_rep (the series family) and of its gradient against float64, the latents of "
          "collapse_precision.py.\nEach mode: the value error, the gradient error, and the gradient error / GPU.")
    lines = table("\nfloat16 kernel of the new code (gpu_dots.emulate: chunk, rounding)", FLOAT16_MODES,
                  kernels.series_lse, gpu_table(args.tables / "new.txt"), L)
    lines += table("\nTF32 kernel of the old code (gpu_dots.emulate: TF32 rounding)", TF32_MODES, old.series_lse,
                   gpu_table(args.tables / "old.txt"), L)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
