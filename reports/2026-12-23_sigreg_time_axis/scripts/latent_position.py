"""cf#528 (the orchestrator, 2026-12-23 20:2x UTC): does the latent h of a backbone depend on the series, or mostly on the
place of the patch in the window? The measure of latent_position_check.py of the orchestrator (2 mean cosines of h), on
real windows, the same windows for each save.

The windows: the GIFT-Eval validation split, as samples.py of reports/2026-12-21_latent_comparison takes it (the univariate
rows, score.context_values with the missing rule of Timestral: the last 32,768 values of each row). Only the short term of
each dataset of score.configs(), thus each series comes one time. Only the rows whose 32,768 values are all finite: then
the patch t is the same time step of each window, and no patch is padding. In each dataset, the rows are drawn with the
seed 0; then a round robin over the datasets (in name order) gives 64 windows. windows.npz keeps them, thus each save and
each new start read the same windows; windows.csv gives the dataset, the series and latents.window_id of each window.
h [n, T, H] of the encoder: latents.encoder_latents (the pass of score.py up to h), on the CPU in fp32, 8 windows at a time.
The backbone reads no frequency label (arch_config labels false): the freq argument has no effect.
The measures, each a mean cosine of h:
  across: 2 different windows (2 different series) at the same patch t, all pairs, all t;
  lag k: one window at the patches t and t + k (k = 1, 4, 16, 64, 512 patches), all t, all windows.
    python3 latent_position.py <code folder> <work folder> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import os
import sys
import time
import warnings

import numpy as np
import torch

WINDOW, N, LAGS, CHUNK = 32768, 64, (1, 4, 16, 64, 512), 8


def take_windows(work):
    """(x [N, WINDOW, 1] float32, labels): from windows.npz of `work`, or drawn and then written there."""
    import latents
    import score
    path = os.path.join(work, "windows.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return torch.from_numpy(z["x"]), [dict(zip(("dataset", "series", "window_id"), r)) for r in z["labels"]]
    from gift_eval.data import Dataset
    warnings.filterwarnings("ignore", category=FutureWarning)
    pools = {}
    for name, term in score.configs():
        if term != "short":
            continue
        whole = Dataset(name=name, term=term, to_univariate=False)
        ds = Dataset(name=name, term=term, to_univariate=True) if whole.target_dim > 1 else whole
        full = []
        for e in ds.validation_dataset:
            if len(e["target"]) < WINDOW:
                continue
            x = score.context_values(e["target"], WINDOW, "timestral")[:, 0].numpy()
            if np.isfinite(x).all():
                full.append((x, f"{name}/{e['item_id']}"))
        if full:
            order = np.random.default_rng(0).permutation(len(full))
            pools[name] = [full[i] for i in order]
        print(f"{name}: {len(full)} rows with {WINDOW} finite values", flush=True)
    xs, labels = [], []
    while len(xs) < N and any(pools.values()):
        for name in sorted(pools):
            if pools[name] and len(xs) < N:
                x, series = pools[name].pop(0)
                xs.append(x)
                labels.append({"dataset": name, "series": series, "window_id": latents.window_id(x)})
    if len(xs) < N or len({l["series"] for l in labels}) < N:
        raise SystemExit(f"{len(xs)} windows of {len({l['series'] for l in labels})} series: fewer than {N}")
    x = np.stack(xs).astype(np.float32)
    np.savez(path + ".tmp.npz", x=x, labels=np.array([[l["dataset"], l["series"], l["window_id"]] for l in labels]))
    os.rename(path + ".tmp.npz", path)
    with open(os.path.join(work, "windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "series", "window_id"], lineterminator="\n")
        w.writeheader()
        w.writerows(labels)
    return torch.from_numpy(x), labels


def cosines(h):
    """(across, {lag: within}) of h [n, T, H] (latent_position_check.py of the orchestrator)."""
    u = torch.nn.functional.normalize(h.double(), dim=-1)
    gram = torch.einsum("atk,btk->tab", u, u)
    off = ~torch.eye(u.shape[0], dtype=torch.bool)
    return gram[:, off].mean().item(), {k: (u[:, :-k] * u[:, k:]).sum(-1).mean().item() for k in LAGS}


def main(code, work, out, saves):
    sys.path.insert(0, code)
    os.makedirs(work, exist_ok=True)
    import latents
    import model as M
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    x, labels = take_windows(work)
    x = x[..., None] if x.dim() == 2 else x
    print(f"{x.shape[0]} windows of {x.shape[1]} values, {len({l['dataset'] for l in labels})} datasets", flush=True)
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
        across, within = cosines(h)
        rows.append({"run": run, "stop_k": k, "save": os.path.basename(path), "windows": h.shape[0], "patches": h.shape[1],
                     "width": h.shape[2], "across_same_patch": f"{across:.4f}",
                     **{f"within_lag{j}": f"{v:.4f}" for j, v in within.items()}})
        print(f"{run} {k}k: across {across:.4f}; " + ", ".join(f"lag {j}: {v:.4f}" for j, v in within.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
