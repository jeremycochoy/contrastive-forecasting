"""cf#528: how the SIGReg terms on h change with the scale of h. The latents are Gaussian, N(0, v) on each of the K = 64
coordinates, with v from 1 (the target of the terms) to 12. The batch term reads 64 rows and 64 patches (64 latents in
each group, as a batch of 64 rows of one channel), the time term 4 rows of 2,048 patches (the patches of one window of
32,768 values). For each v: the term and its derivative with respect to the scale sqrt(v). On the CPU, in float64:
    python3 sigreg_scale_check.py <code folder> > ../results/sigreg_scale_check.txt
"""
import sys

import torch

K, VARIANCES = 64, (1.0, 2.0, 4.0, 6.0, 12.0)


def term_and_slope(term, latents, variance, projections):
    scale = torch.tensor(variance ** 0.5, dtype=torch.float64, requires_grad=True)
    pad = torch.zeros(latents.shape[:3], dtype=torch.bool)
    value = term(latents * scale, pad, a=projections)
    slope, = torch.autograd.grad(value, scale)
    return value.item(), slope.item()


def main():
    sys.path.insert(0, sys.argv[1])
    import loss
    torch.manual_seed(0)
    batch_latents = torch.randn(64, 64, 1, K, dtype=torch.float64)
    time_latents = torch.randn(4, 2048, 1, K, dtype=torch.float64)
    projections = loss.projections(batch_latents.float(), 1024).double()
    print("variance per coordinate, sigreg_batch, its slope, sigreg_time, its slope")
    for v in VARIANCES:
        batch = term_and_slope(loss.sigreg_batch, batch_latents, v, projections)
        time = term_and_slope(loss.sigreg_time, time_latents, v, projections)
        print(f"{v:4.1f}, {batch[0]:.4f}, {batch[1]:+.4f}, {time[0]:.4f}, {time[1]:+.4f}")


if __name__ == "__main__":
    main()
