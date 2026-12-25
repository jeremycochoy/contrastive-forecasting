"""cf#528 run 3 (run_brief_r3.md, "The stop rule at the 5k check"): is the code of h trivial in time? On the 64 windows of
the latent check (windows.npz of latent_position.py: 32,768 finite values each, thus 2,048 real patches), h [n, T, H] of the
encoder (latents.encoder_latents, the pass of score.py up to h, on the CPU in fp32, 8 windows at a time). One linear map with
a bias from h(t) to h(t+1), by least squares over all the pairs of consecutive patches of all the windows together (float64).
R2 = 1 - (the sum of the squared residuals) / (the sum of the squared deviations of h(t+1) from its mean), summed over the H
dimensions. Also the R2 of the copy h(t+1) = h(t), with no fit (it can be negative).
The rule: L_align (the mean of steps 4,901 to 5,000) under 0.1 and R2 above 0.95 at the 5k save: stop the trainer after its
next save.
    python3 latent_r2.py <code folder> <work folder with windows.npz> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import os
import sys
import time

import numpy as np
import torch

CHUNK = 8


def fit(h):
    """(R2 of the linear map with a bias, R2 of the copy, number of pairs) for h [n, T, H]."""
    x = h[:, :-1].reshape(-1, h.shape[-1]).double()
    y = h[:, 1:].reshape(-1, h.shape[-1]).double()
    a = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    sol = torch.linalg.lstsq(a, y, driver="gelsd").solution
    tot = ((y - y.mean(0)) ** 2).sum()
    lin = 1 - (((y - a @ sol) ** 2).sum() / tot).item()
    copy = 1 - (((y - x) ** 2).sum() / tot).item()
    return lin, copy, len(x)


def main(code, work, out, saves):
    sys.path.insert(0, code)
    import latents
    import model as M
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    z = np.load(os.path.join(work, "windows.npz"), allow_pickle=False)
    x = torch.from_numpy(z["x"])
    x = x[..., None] if x.dim() == 2 else x
    print(f"{x.shape[0]} windows of {x.shape[1]} values", flush=True)
    rows = []
    for spec in saves:
        tag, path = spec.split("=", 1)
        run, k = tag.split(":")
        t0 = time.time()
        backbone = M.load_backbone(path, "cpu", "fp32")
        with torch.no_grad():
            h = torch.cat([latents.encoder_latents(backbone, x[i:i + CHUNK], "H").float() for i in range(0, len(x), CHUNK)])
        if not torch.isfinite(h).all():
            raise SystemExit(f"{path}: h has values that are not finite")
        lin, copy, n = fit(h)
        rows.append({"run": run, "stop_k": k, "save": os.path.basename(path), "windows": h.shape[0], "patches": h.shape[1],
                     "width": h.shape[2], "pairs": n, "r2_linear_bias": f"{lin:.4f}", "r2_copy": f"{copy:.4f}"})
        print(f"{run} {k}k: R2 of the linear map with a bias {lin:.4f}; R2 of the copy h(t+1) = h(t) {copy:.4f}; {n} pairs "
              f"({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
