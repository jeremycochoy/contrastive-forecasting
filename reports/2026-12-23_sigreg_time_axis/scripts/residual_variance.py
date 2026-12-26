"""cf#528, run 3: the value c of SIGReg on the forecast residual (train.py --residual-variance), from trained backbones.

r = sphere(h(t + 1)) - f(t): the latent of the encoder at the patch t + 1 on the sphere of the forecaster, minus its
forecast at the horizon 1 (the query token of the patch t + 1 in a block of 1 patch: it reads all the patches up to t,
TB.unit_blocks), as train.forecast_residual. c = the mean over the K coordinates of the variance of r, over the 64
windows of latent_position.py (windows.npz) and each patch t. sphere(h) and f lie on the sphere of radius sqrt(K), thus
each coordinate has a variance near 1, and c is a share of it. The columns also give the scale of h before the sphere
(its mean square per coordinate, and its 2 parts: the mean vector and the variance) and the mean cosine of h and f.
c_before_sphere: c of r = h(t + 1) - f(t) with h and f before the sphere (f after the RMSNorm of the forecaster,
train.py --residual-before-sphere true), with the mean square of f before the sphere.
The pass: latents.encoder_latents (as latent_position.py), then the query tokens of model.queries, on the CPU in fp32,
8 windows at a time. The windows have no padding.
    python3 residual_variance.py <code folder> <folder of windows.npz> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import os
import sys
import time

import numpy as np
import torch

CHUNK = 8


def horizon_1_forecasts(backbone, h, TB, on_sphere=True):
    """[n, T, H]: the query token of each patch in a block of 1 patch, thus its forecast from all the patches before
    it. h [n, T, H] of windows with no padding: the blocks start at the patch 1."""
    n, T, _ = h.shape
    p = torch.arange(T)
    active = (p >= 1)[None].expand(n, T)
    anchor = torch.where(active, p, 0)
    return backbone.queries(h, TB.key_validity(torch.zeros(n, T, dtype=torch.bool)), anchor, active, None, on_sphere)


def residual_stats(h, q):
    """(c, the mean square of the mean of r, the mean of the squared norm of r over K): r = h(t + 1) - f(t) for the
    patches t = 0 .. T - 2 of each window, f(t) = q at the patch t + 1."""
    r = (h[:, 1:] - q[:, 1:]).reshape(-1, h.shape[-1]).double()
    return r.var(dim=0).mean().item(), r.mean(dim=0).pow(2).mean().item(), r.pow(2).mean().item()


def main(code, work, out, saves):
    sys.path.insert(0, code)
    import latents
    import model as M
    import timestral_blocks as TB
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    x = torch.from_numpy(np.load(os.path.join(work, "windows.npz"), allow_pickle=False)["x"])
    x = x[..., None] if x.dim() == 2 else x
    rows = []
    for spec in saves:
        tag, path = spec.split("=", 1)
        run, k = tag.split(":")
        t0 = time.time()
        backbone = M.load_backbone(path, "cpu", "fp32")
        with torch.no_grad():
            h = torch.cat([latents.encoder_latents(backbone, x[i:i + CHUNK], "H").float()
                           for i in range(0, len(x), CHUNK)])
            q = torch.cat([horizon_1_forecasts(backbone, h[i:i + CHUNK], TB) for i in range(0, len(h), CHUNK)])
            q_pre = torch.cat([horizon_1_forecasts(backbone, h[i:i + CHUNK], TB, False)
                               for i in range(0, len(h), CHUNK)])
        if not (torch.isfinite(h).all() and torch.isfinite(q).all()):
            raise SystemExit(f"{path}: h or f has values that are not finite")
        c, mean_sq, norm_sq = residual_stats(backbone.sphere(h), q)
        c_pre = residual_stats(h, q_pre)[0]
        cos_h_f = torch.nn.functional.cosine_similarity(h[:, 1:], q[:, 1:], dim=-1).mean().item()
        flat = h.reshape(-1, h.shape[-1]).double()
        rows.append({"run": run, "stop_k": k, "save": os.path.basename(path), "windows": h.shape[0],
                     "patches": h.shape[1], "width": h.shape[2], "c": f"{c:.4f}", "mean_r_sq": f"{mean_sq:.4f}",
                     "r_sq_per_coordinate": f"{norm_sq:.4f}", "h_sq_per_coordinate": f"{h.double().pow(2).mean():.4f}",
                     "h_mean_sq_per_coordinate": f"{flat.mean(dim=0).pow(2).mean():.4f}",
                     "h_variance_per_coordinate": f"{flat.var(dim=0).mean():.4f}", "cos_h_f": f"{cos_h_f:.4f}",
                     "c_before_sphere": f"{c_pre:.4f}",
                     "f_before_sphere_sq_per_coordinate": f"{q_pre[:, 1:].double().pow(2).mean():.4f}"})
        print(f"{run} {k}k: c {c:.4f}, mean of r squared {mean_sq:.4f}, r squared per coordinate {norm_sq:.4f}, "
              f"h squared per coordinate {h.double().pow(2).mean():.4f}, cos(h, f) {cos_h_f:.4f}, "
              f"c before the sphere {c_pre:.4f}, f before the sphere squared {q_pre[:, 1:].double().pow(2).mean():.4f}"
              f" ({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
