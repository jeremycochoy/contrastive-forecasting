"""cf#528: the content of the forecast f, the early check of a run, on the 64 windows of latent_position.py
(windows.npz of its work folder). For each save, on the CPU (the backbone in float32, the ridge fit in float64):
- content_of_f: a ridge fit from the forecast f of each patch (made from the patches before it) to the 16 values of that
  patch (the normalised input), with 4 folds by dataset: the R² over the 4 test folds, and the R² of each fold.
- content_of_x4: the same fit from the 4 patches before the patch (the baseline).
- content_of_h: the same fit from sphere(h) of each patch to the values of that patch.
- forecast_r2: the share of the variance of sphere(h) around its mean that f explains.
- swap: the change of sphere(h_t) when the patch t comes from another window, over 2 x the variance of sphere(h), at
  the patches 400 and 1,000.
    python3 content_of_f.py <code folder> <windows.npz> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import sys
import time

import numpy as np
import torch

FOLDS, PENALTY, CHUNK, PATCH, WIDTH, SWAP_AT = 4, 1e-2, 8, 16, 64, (400, 1000)
COLUMNS = ["run", "stop_k", "save", "content_of_f", "fold_1", "fold_2", "fold_3", "fold_4", "content_of_x4",
           "content_of_h", "forecast_r2", "swap", "swap_400", "swap_1000", "seconds"]


def windows(path):
    data = np.load(path)
    x = torch.from_numpy(data["x"])
    names = data["labels"][:, 0]
    order = sorted(set(names))
    return (x if x.dim() == 3 else x[..., None]), np.array([order.index(n) % FOLDS for n in names])


def encoder_inputs(model, backbone, x):
    ids = [torch.zeros(len(x), dtype=torch.long)] * 2
    values = backbone.rev_norm(x)
    pad_mask = backbone.rev_norm.pad_mask
    return backbone.inputs(values, *ids, pad=pad_mask), model.patch_padding(pad_mask, backbone.W)


def encode(backbone, xr, pad):
    return torch.cat([backbone.encode(xr[i:i + CHUNK], pad[i:i + CHUNK])[0][:, :, 0].float()
                      for i in range(0, len(xr), CHUNK)])


def forecast_chunk(blocks, backbone, h, anchors, active):
    valid = blocks.key_validity(torch.zeros(h.shape[:2], dtype=torch.bool))
    return backbone.queries(h, valid, anchors, active)


def forecasts(blocks, backbone, h):
    n, T = h.shape[:2]
    position = torch.arange(T)
    active = (position >= 1)[None].expand(n, T)
    anchors = torch.where(active, position, 0)
    return torch.cat([forecast_chunk(blocks, backbone, h[i:i + CHUNK], anchors[i:i + CHUNK], active[i:i + CHUNK])
                      for i in range(0, n, CHUNK)])


def ridge_r2(X, Y, fold):
    X, Y, missed, spread, per_fold = X.double(), Y.double(), 0.0, 0.0, []
    for k in range(FOLDS):
        train, test = torch.from_numpy(fold != k), torch.from_numpy(fold == k)
        A, B, C, D = (a[i].reshape(-1, a.shape[-1]) for a, i in ((X, train), (Y, train), (X, test), (Y, test)))
        mean, std, target = A.mean(0), A.std(0) + 1e-9, B.mean(0)
        A, C = (A - mean) / std, (C - mean) / std
        W = torch.linalg.solve(A.T @ A + PENALTY * len(A) * torch.eye(A.shape[1], dtype=A.dtype), A.T @ (B - target))
        error, total = ((D - target - C @ W) ** 2).sum().item(), ((D - target) ** 2).sum().item()
        missed, spread = missed + error, spread + total
        per_fold.append(1 - error / total)
    return 1 - missed / spread, per_fold


def swap_change(backbone, xr, pad, s, variance, t):
    swapped = xr[:, :t + 1].clone()
    swapped[:, t] = xr.roll(1, 0)[:, t]
    s2 = backbone.sphere(encode(backbone, swapped, pad[:, :t + 1]))
    return (s2[:, t] - s[:, t]).pow(2).mean().item() / (2 * variance)


def measure(model, blocks, path, x, fold):
    backbone = model.load_backbone(path, "cpu", "fp32").eval()
    xr, pad = encoder_inputs(model, backbone, x)
    v, T = xr[:, :, 0, :PATCH].float(), xr.shape[1]
    h = encode(backbone, xr, pad)
    f, s = forecasts(blocks, backbone, h), backbone.sphere(h)
    variance = (s - s.reshape(-1, WIDTH).mean(0)).pow(2).mean().item()
    content, folds = ridge_r2(f[:, 1:], v[:, 1:], fold)
    past = torch.cat([v[:, 3 - k:T - 1 - k] for k in range(4)], -1)
    swaps = [swap_change(backbone, xr, pad, s, variance, t) for t in SWAP_AT]
    return [content, *folds, ridge_r2(past, v[:, 4:], fold)[0], ridge_r2(s, v, fold)[0],
            1 - (s[:, 1:] - f[:, 1:]).pow(2).mean().item() / variance, float(np.mean(swaps)), *swaps]


def main(code, windows_path, out, specs):
    sys.path.insert(0, code)
    import model
    import timestral_blocks
    torch.set_num_threads(3)
    x, fold = windows(windows_path)
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for spec in specs:
            (run, stop), path = spec.split("=", 1)[0].split(":"), spec.split("=", 1)[1]
            start = time.time()
            with torch.no_grad():
                values = measure(model, timestral_blocks, path, x, fold)
            writer.writerow([run, stop, path.rsplit("/", 1)[-1]] + [round(v, 4) for v in values]
                            + [round(time.time() - start)])
            handle.flush()
            print(run, stop, f"content_of_f {values[0]:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
