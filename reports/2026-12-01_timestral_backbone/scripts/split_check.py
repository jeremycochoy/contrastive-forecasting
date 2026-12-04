"""The contrastive loss above its floor, split into 3 parts, on the saves of a run (cf#513).

Run from the repository root at the commit of the run, as pull_check.py (--rows 64, then 256). For each anchor of the pooled term:
  L - L_min = log(P + Q) - log P - log(1 + K e^(-1/tau) / 2)
            ~ (log Q - log K) + (log P_max - log P)      (Q >> P: the residual is in the output)
  negatives part: log Q - log K, the excess of the negatives above a mean cosine of 0.
  positives part: log P_max - log P, P_max = 2 e^(1/tau), the gap of the numerator to its maximum.
The positives part splits exactly along the straight path from (s_f, s_r) to (1, 1):
  forecast part = (1 - s_f) / tau x mean_t w_f(t), latent part = (1 - s_r) / tau x mean_t (1 - w_f(t)),
  with w_f(t) = sigmoid((1 - t) (s_f - s_r) / tau), the share of the forecast pair along the path.
Compute K for each anchor with all vectors in the batch set to 0, so that each denominator is 2 + K.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train as T  # noqa: E402
from pull_check import pooled_fraction  # noqa: E402

PATH_POINTS = 64


def forward(model, x, freq_ids, seas_ids):
    """(h, teacher, pad, f, no_forecast) of the training step (no sign flip, no mixup)."""
    x_norm, start = model.rev_norm(x), model.rev_norm.start_mask
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    first = M.HostCopy(TB.first_real(T.rows_of(zero_pad)))
    xr = model.inputs(x_norm, freq_ids, seas_ids, None, None, pad=model.rev_norm.pad_mask)
    _, h, _ = model(xr, zero_pad)
    teacher = model.teacher(xr, zero_pad)
    pad = zero_pad | T.start_window_anchors(start, model.W)
    f, no_forecast = T.query_forecasts(model, h, zero_pad, first)
    return h, teacher, pad, f, no_forecast


def split(model, x, freq_ids, seas_ids, args):
    tau = args.tau
    h, teacher, pad, f, no_forecast = forward(model, x, freq_ids, seas_ids)
    loss_a, s_f, s_r, p, keep = pooled_fraction(f, h, teacher, pad, tau, args.negatives, no_forecast)
    zero = torch.zeros_like(h)
    zero_loss, _, _, _, keep0 = pooled_fraction(zero, zero, zero, pad, tau, args.negatives, no_forecast)
    assert torch.equal(keep, keep0)
    k = keep
    s_f, s_r, loss_a, p = s_f[k].double(), s_r[k].double(), loss_a[k].double(), p[k].double()
    K = 2 * torch.exp(zero_loss[k].double()) - 2
    log_p = torch.logaddexp(s_f / tau, s_r / tau)
    log_q = loss_a + log_p + torch.log1p(-p)            # log D + log(1 - P / D)
    neg = log_q - torch.log(K)
    pos = math.log(2) + 1 / tau - log_p
    t = (torch.arange(PATH_POINTS, dtype=torch.float64) + 0.5) / PATH_POINTS
    w_f = torch.sigmoid((1 - t).view(-1, 1) * (s_f - s_r).view(1, -1) / tau).mean(dim=0)
    fore, lat = (1 - s_f) / tau * w_f, (1 - s_r) / tau * (1 - w_f)
    above = loss_a - torch.log1p(K * math.exp(-1 / tau) / 2)
    return dict(anchors=int(k.sum()), l_joint=float(loss_a.mean()), above_floor=float(above.mean()),
                negatives=float(neg.mean()), positives=float(pos.mean()), forecast=float(fore.mean()),
                latent=float(lat.mean()), path_check=float((fore + lat - pos).abs().max()),
                residual=float((above - neg - pos).abs().max()), k_mean=float(K.mean()),
                s_f=float(s_f.mean()), s_r=float(s_r.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--saves", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    args = T.parse_args(a.flags.split() + ["--device", "cpu", "--batch-size", str(a.rows)])
    L.KERNELS = "torch"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    stream = data.batches(args.batch_size, **shares, seed=args.seed, position=0, index=args.data_index,
                          root=args.data_root, channels=args.channels, window=args.window)
    x, freq_ids, seas_ids = next(stream)
    model, _ = T.build(args, torch.device("cpu"))
    results = []
    for path in a.saves:
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.train()
        torch.manual_seed(1234)
        with torch.no_grad():
            res = split(model, x, freq_ids, seas_ids, args)
        res["save"] = os.path.basename(path)
        results.append(res)
        print(json.dumps(res), flush=True)
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
