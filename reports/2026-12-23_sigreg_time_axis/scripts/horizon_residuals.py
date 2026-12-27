"""cf#528, run 3: the forecast residual of a backbone at each horizon, in the pass of training and in the pass of the
residual term, on the 64 windows of latent_position.py (windows.npz).

The pass of training: the query tokens with the random blocks of 1 to block_size patches (TB.sample_blocks, 4 draws with
the seeds 0 to 3). The query token of the patch p forecasts h(p) from the patches before its block: the horizon is
p - anchor(p) + 1, thus 1 for the first query of each block. The pass of the term: blocks of 1 patch (horizon 1 at each
patch). The measure: the mean square of r = sphere(h(p)) - f(p) per coordinate, thus 2 - 2 cos(h(p), f(p)), because
sphere(h) and f lie on the sphere of radius sqrt(K) (train.forecast_residual). The pass of training gives it at the
horizons 1, 16 and 64, and over all its patches (as L_align, but on the windows).
    python3 horizon_residuals.py <code folder> <folder of windows.npz> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import os
import sys
import time

import numpy as np
import torch

CHUNK, DRAWS, HORIZONS = 8, 4, (1, 16, 64)


def mean_square(h, q, keep):
    """(the mean over the kept patches of |h - q|^2 / K, their count)."""
    r2 = (h - q).double().pow(2).mean(dim=-1)
    return (r2[keep].sum().item(), int(keep.sum()))


def passes(backbone, h, TB):
    """{name: (sum, count)}: the residual of the pass of the term at the horizon 1, and of the pass of training at each
    horizon of HORIZONS and over all its patches. h [n, T, H] of windows with no padding: the blocks start at patch 1."""
    n, T, _ = h.shape
    valid = TB.key_validity(torch.zeros(n, T, dtype=torch.bool))
    p = torch.arange(T)
    start = torch.ones(n, dtype=torch.long)
    unit_anchor, unit_active = TB.unit_blocks(start, T)
    target = backbone.sphere(h)
    sums = {"term_h1": mean_square(target, backbone.queries(h, valid, unit_anchor, unit_active), unit_active)}
    for seed in range(DRAWS):
        anchor, active = TB.sample_blocks(start, T, backbone.block_size, generator=torch.Generator().manual_seed(seed))
        q = backbone.queries(h, valid, anchor, active)
        horizon = p[None] - anchor + 1
        for name, keep in [(f"train_h{k}", active & (horizon == k)) for k in HORIZONS] + [("train_all", active)]:
            s, c = mean_square(target, q, keep)
            old = sums.get(name, (0.0, 0))
            sums[name] = (old[0] + s, old[1] + c)
    return sums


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
        total = {}
        with torch.no_grad():
            h = torch.cat([latents.encoder_latents(backbone, x[i:i + CHUNK], "H").float() for i in range(0, len(x), CHUNK)])
            for i in range(0, len(h), CHUNK):
                for name, (s, c) in passes(backbone, h[i:i + CHUNK], TB).items():
                    old = total.get(name, (0.0, 0))
                    total[name] = (old[0] + s, old[1] + c)
        row = {"run": run, "stop_k": k, "save": os.path.basename(path)}
        for name, (s, c) in total.items():
            row[name] = f"{s / max(c, 1):.4f}"
            row[f"{name}_count"] = c
        rows.append(row)
        print(f"{run} {k}k: " + ", ".join(f"{n} {s / max(c, 1):.4f} ({c})" for n, (s, c) in total.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
