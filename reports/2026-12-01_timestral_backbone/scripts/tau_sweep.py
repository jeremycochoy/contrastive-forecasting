"""The pull of the 2 positive pairs as a function of tau, with the cosines of one save kept the same (cf#513).

Run from the repository root at the commit of the run, as pull_check.py (--save <the 50k save>).
Run one forward pass of the training step for each batch. Then compute, for each tau:
  - the contrastive fraction at this tau (pull_check.pooled_fraction)
  - the share of each pair in the numerator
  - the gradient norm of each pair alone on the student weights (the parts of pull_check.measure at this tau).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import loss as L  # noqa: E402
import train as T  # noqa: E402
from pull_check import grad_norms, pooled_fraction  # noqa: E402
from split_check import forward  # noqa: E402

TAUS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def sweep(model, x, freq_ids, seas_ids, args):
    h, teacher, pad, f, no_forecast = forward(model, x, freq_ids, seas_ids)
    named = [(k, v) for k, v in model.named_parameters() if v.requires_grad and not k.startswith("teacher_")]
    out = []
    for i, tau in enumerate(TAUS):
        _, s_f, s_r, p, keep = pooled_fraction(f, h, teacher, pad, tau, args.negatives, no_forecast)
        w_f = torch.sigmoid((s_f - s_r) / tau).detach()
        c = (1 - p).detach() / tau
        n = keep.sum()
        part_f = -(c * w_f * s_f)[keep].sum() / n
        part_r = -(c * (1 - w_f) * s_r)[keep].sum() / n
        last = i == len(TAUS) - 1
        out.append(dict(tau=tau, share_f=float(w_f[keep].mean()), p_mean=float(p[keep].mean()),
                        grad_f=grad_norms(part_f, named, retain=True),
                        grad_r=grad_norms(part_r, named, retain=not last)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--batches", type=int, default=2)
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
    fixed = [next(stream) for _ in range(a.batches)]
    model, _ = T.build(args, torch.device("cpu"))
    model.load_state_dict(torch.load(a.save, map_location="cpu"))
    model.train()
    results = []
    for i, (x, freq_ids, seas_ids) in enumerate(fixed):
        torch.manual_seed(1234 + i)
        for r in sweep(model, x, freq_ids, seas_ids, args):
            r.update(batch=i, save=os.path.basename(a.save))
            results.append(r)
            print(json.dumps(r), flush=True)
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
