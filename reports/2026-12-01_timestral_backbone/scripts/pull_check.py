"""The pull of the 2 positive pairs of the contrastive loss, on the saves of a run (cf#513).

Run from the repository root at the commit of the run (train.py, loss.py, model.py), on the CPU:

    python3 reports/2026-12-01_timestral_backbone/scripts/pull_check.py --flags "<the flags of the run>" \
        --saves <save.pth> ... --rows 16 --batches 2 --out pull_cw1.json

For each save and each fixed batch: the forward of the training step (train.latent_objective, no
sign flip, no mixup), then for each anchor of the pooled contrastive term:
  s_f = cos(f_t, h^T_t+1), the forecast pair, and s_r = cos(h_t, h^T_t), the representation pair.
  p = numerator / denominator of the fraction.
  the share of each pair in the numerator: w_f = sigmoid((s_f - s_r) / tau), w_r = 1 - w_f.
The gradient of the term splits into 3 parts. Each part is backpropagated alone to the student weights:
  forecast pair: -mean((1 - p) w_f s_f) / tau, representation pair: -mean((1 - p) w_r s_r) / tau,
  negatives: the rest of the term (the term minus the 2 parts, with p and w detached).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train as T  # noqa: E402


def pooled_fraction(f, h, teacher, pad, tau, negatives, no_forecast):
    """L.contrastive_losses with no rollout, with its tensors for each anchor:
    (loss of each anchor, s_f, s_r, p, keep)."""
    anchor_h = F.normalize(h, p=2, dim=-1)[:, :-1]
    teacher = F.normalize(teacher.detach(), p=2, dim=-1)
    negs_h = L.h_negatives(anchor_h, teacher, pad, tau, negatives, key_first=True)
    s_r = L.cos(anchor_h, teacher[:, :-1])
    fore, key = F.normalize(f, p=2, dim=-1), teacher
    pad_f = pad | no_forecast
    anchor, drop = fore[:, :-1], pad_f[:, :-1] | pad[:, 1:]
    s_f = L.cos(key[:, 1:], anchor)
    pos = torch.stack([s_f / tau, s_r / tau])
    negs = [torch.logsumexp(torch.stack(negs_h), dim=0)] if negs_h else []
    if "forecasts" in negatives:
        negs.append(L.zy_lse(fore[:, 1:], anchor, pad_f[:, 1:], tau))
    if "rows" in negatives:
        negs.append(L.cross_batch_lse(anchor, key[:, 1:], pad[:, 1:], tau))
    negs = torch.logsumexp(torch.stack(negs), dim=0).masked_fill(drop, L.NEG_INF)
    total = torch.logsumexp(negs, dim=0, keepdim=True)
    log_num = torch.logsumexp(pos, dim=0)
    log_denom = torch.logsumexp(torch.cat([pos, total.expand_as(s_f).unsqueeze(0)]), dim=0)
    return log_denom - log_num, s_f, s_r, torch.exp(log_num - log_denom), ~drop


def group_of(name):
    """The 3 parts of the student: the patch embedding, the encoder layers, the forecaster (the
    forecaster layers, the query token and their norm)."""
    if name.startswith("encoder."):
        return "patch_embedding"
    if name.startswith(("transformer.encoder_layers", "transformer.encoder_norm")):
        return "encoder_layers"
    return "forecaster"


def grad_norms(scalar, named, retain):
    """{group: norm} of the gradient of scalar on the student weights, by part (group_of)."""
    grads = torch.autograd.grad(scalar, [p for _, p in named], retain_graph=retain, allow_unused=True)
    sq = {}
    for (name, _), g in zip(named, grads):
        if g is not None:
            group = group_of(name)
            sq[group] = sq.get(group, 0.0) + float(g.pow(2).sum())
    out = {k: v ** 0.5 for k, v in sq.items()}
    out["all"] = sum(sq.values()) ** 0.5
    return out


def measure(model, x, freq_ids, seas_ids, args):
    x_norm, start = model.rev_norm(x), model.rev_norm.start_mask
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    first = M.HostCopy(TB.first_real(T.rows_of(zero_pad)))
    xr = model.inputs(x_norm, freq_ids, seas_ids, None, None, pad=model.rev_norm.pad_mask)
    _, h, _ = model(xr, zero_pad)
    teacher = model.teacher(xr, zero_pad)
    pad = zero_pad | T.start_window_anchors(start, model.W)
    fq, no_forecast = T.query_forecasts(model, h, zero_pad, first)
    per_anchor, s_f, s_r, p, keep = pooled_fraction(fq, h, teacher, pad, args.tau, args.negatives, no_forecast)
    check = L.contrastive_losses(fq, h, teacher, [], pad, args.tau, args.negatives, no_forecast)[0]
    tau = args.tau
    w_f = torch.sigmoid((s_f - s_r) / tau).detach()
    c = (1 - p).detach() / tau
    n = keep.sum()
    part_f = -(c * w_f * s_f)[keep].sum() / n
    part_r = -(c * (1 - w_f) * s_r)[keep].sum() / n
    term = per_anchor[keep].sum() / n
    named = [(k, v) for k, v in model.named_parameters() if v.requires_grad and not k.startswith("teacher_")]
    k = keep
    res = dict(anchors=int(n), l_joint=float(term), l_joint_code=float(check),
               s_f=float(s_f[k].mean()), s_r=float(s_r[k].mean()),
               s_f_q=[float(v) for v in torch.quantile(s_f[k].float(), torch.tensor([0.1, 0.5, 0.9]))],
               s_r_q=[float(v) for v in torch.quantile(s_r[k].float(), torch.tensor([0.1, 0.5, 0.9]))],
               p_mean=float(p[k].mean()), p_max=float(p[k].max()),
               w_f=float(w_f[k].mean()), share_f_tau={})
    for t in (0.1, 0.3, 1.0, 2.0):
        res["share_f_tau"][str(t)] = float(torch.sigmoid((s_f - s_r) / t)[k].mean())
    res["grad_f"] = grad_norms(part_f, named, retain=True)
    res["grad_r"] = grad_norms(part_r, named, retain=True)
    res["grad_neg"] = grad_norms(term - part_f - part_r, named, retain=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--saves", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=32)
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
    results = []
    for path in a.saves:
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.train()
        for i, (x, freq_ids, seas_ids) in enumerate(fixed):
            torch.manual_seed(1234 + i)
            res = measure(model, x, freq_ids, seas_ids, args)
            res.update(save=os.path.basename(path), batch=i)
            results.append(res)
            print(json.dumps(res), flush=True)
            json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
