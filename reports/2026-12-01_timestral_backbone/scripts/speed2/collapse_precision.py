"""The precision of the series negatives where the latents collapse (#513, round 2 of the speed changes): the relative
error of L_rep (the series family only) and of its gradient against float64. For the fused kernel of a code (the
float16 products of the new code, the TF32 products of the old code), the float32 products of torch, and the TF32
products of torch. Each latent is u + spread * noise / sqrt(H) on the unit sphere, for one direction u: the cosine of
2 latents is about 1 - spread^2. ``opposite``: the latents of the odd rows are near -u.

    CUDA_VISIBLE_DEVICES=0 python3 collapse_precision.py /home/jupyter/cf_runs/cf-513/speed3/code/new > new.txt
    CUDA_VISIBLE_DEVICES=0 python3 collapse_precision.py /home/jupyter/cf_runs/cf-513/speed3/code/old > old.txt
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
import loss as L  # noqa: E402

B, T, C = 6, 33, 1


def latents(H, spread, opposite, seed=0):
    """(h, the teacher key, the padding) in float64: the first third of row 0 and the whole row 2 are padding."""
    g = torch.Generator().manual_seed(seed)
    u = F.normalize(torch.randn(H, generator=g, dtype=torch.float64), dim=0)
    side = torch.ones(B, 1, 1, 1, dtype=torch.float64)
    side[1::2] = -1.0 if opposite else 1.0
    near = lambda: F.normalize(side * u + spread * torch.randn(B, T, C, H, generator=g, dtype=torch.float64) / H ** 0.5,
                               dim=-1)
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :T // 3], pad[2] = True, True
    return near(), near(), pad


def value_and_grad(kernels, tf32, dtype, h, key, pad, tau):
    """(L_rep, its gradient to h) with the fused kernel or the torch code, in ``dtype``."""
    L.KERNELS = kernels
    torch.backends.cuda.matmul.allow_tf32 = tf32
    x = h.to("cuda", dtype).requires_grad_(True)
    value = L.rep_loss(x, key.to("cuda", dtype), pad.to("cuda"), tau, negatives=("series",))
    value.backward()
    return value.item(), x.grad.double().cpu()


def main():
    print("H, spread, opposite, tau: the relative error of L_rep and of its gradient, against float64")
    print(f"{'H':>4} {'spread':>6} {'opp':>3} {'tau':>4} | {'kernel':>17} | {'torch fp32':>17} | {'torch tf32':>17}")
    for H in (320, 64):
        for spread, opposite in ((0.02, False), (0.1, False), (0.5, False), (2.0, False), (0.1, True)):
            for tau in (0.1, 0.3, 1.0, 2.5):
                h, key, pad = latents(H, spread, opposite)
                v64, g64 = value_and_grad("torch", False, torch.float64, h, key, pad, tau)
                cells = []
                for kernels, tf32 in (("fused", False), ("torch", False), ("torch", True)):
                    v, g = value_and_grad(kernels, tf32, torch.float32, h, key, pad, tau)
                    cells.append(f"{abs(v / v64 - 1):8.1e} {float((g - g64).norm() / g64.norm()):8.1e}")
                print(f"{H:>4} {spread:>6} {opposite:>3d} {tau:>4} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
