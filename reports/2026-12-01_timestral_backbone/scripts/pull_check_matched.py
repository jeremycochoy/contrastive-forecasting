"""The gradient of each part of the training loss, on saves of 2 runs (cf#513, the check "Verify first" of the expert,
PR #518 comment 7552197128). The question: is the push of the f-side negatives on the forecaster small against the
pull of the forecast pair?

Run from the code folder of the runs (train.py, loss.py, model.py of 3ca9ebd8). Each case has its flags and its save:

    cd /workspace/cf513/code_3ca9ebd8
    python3 pull_check_matched.py --case A "<FLAGS of A>" <save of A> --case B "<FLAGS of B>" <save of B> --out x.json

For each case and each fixed batch: the forward of the training step (train.latent_objective, no sign flip, no
mixup), then the 6 parts of the loss, each at its weight in the loss:
  1. the forecast pair (pull) and 2. the representation pair (pull): as pull_check.py, with p and w detached.
  3. the f-side negatives (push) and 4. the h-side negatives (push): log_denom of L.contrastive_losses, with the
     positives and the families of the other side detached.
  5. SIGReg(e) and 6. SIGReg(h): as latent_objective.
For each part: the norm of its gradient on the student weights, by group (group_of). On the unit forecasts (the
tensor anchor of the f side), the mean over the kept anchors of: the norm of the gradient of part 1 and of part 3,
and the norm of kbar, the softmax-weighted mean key of the f negatives of the anchor. In paper mode, the forecasts
family also pushes the next forecast (its key). The weight norms include this push, the anchor norms do not.
The 2 checks: |g3 + g4 - g_push| / |g_push| on all the student weights (g_push: the term minus parts 1 and 2, as
pull_check.py), and the loss of the parts against the loss of latent_objective on the same batch and random draws.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train as T  # noqa: E402

GROUPS = ("patch_embedding", "encoder_layers", "forecaster")
DATA_ARGS = ("seed", "batch_size", "mix", "arma_ratio", "composite_ratio", "crossfade_ratio", "triplets",
             "data_index", "data_root", "channels", "window")


def group_of(name):
    """The 3 parts of the student (pull_check.py): the patch embedding, the encoder layers, the forecaster (the
    forecaster layers, the query token and their norm)."""
    if name.startswith("encoder."):
        return "patch_embedding"
    if name.startswith(("transformer.encoder_layers", "transformer.encoder_norm")):
        return "encoder_layers"
    return "forecaster"


def grads_of(scalar, named):
    """The gradient of scalar on each student weight: zeros for a weight that scalar does not read."""
    grads = torch.autograd.grad(scalar, [p for _, p in named], retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for (_, p), g in zip(named, grads)]


def norms(grads, named):
    """{group: norm} of a gradient on the student weights, and "all"."""
    sq = dict.fromkeys(GROUPS, 0.0)
    for (name, _), g in zip(named, grads):
        sq[group_of(name)] += float(g.double().pow(2).sum())
    return {**{k: v ** 0.5 for k, v in sq.items()}, "all": sum(sq.values()) ** 0.5}


def forward(model, x, freq_ids, seas_ids):
    """(f, no_forecast, h, e, teacher, pad) of train.latent_objective with the query tokens."""
    x_norm, start = model.rev_norm(x), model.rev_norm.start_mask
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    first = M.HostCopy(TB.first_real(T.rows_of(zero_pad)))
    xr = model.inputs(x_norm, freq_ids, seas_ids, None, None, pad=model.rev_norm.pad_mask)
    _, h, e = model(xr, zero_pad)
    teacher = model.teacher(xr, zero_pad)
    pad = zero_pad | T.start_window_anchors(start, model.W)
    f, no_forecast = T.query_forecasts(model, h, zero_pad, first)
    return f, no_forecast, h, e, teacher, pad


def fraction(f, h, teacher, pad, no_forecast, args):
    """The tensors of L.contrastive_losses at depth 0, with the 2 positive pairs."""
    tau, negatives = args.tau, args.negatives
    anchor_h = F.normalize(h, p=2, dim=-1)[:, :-1]
    teacher = F.normalize(teacher.detach(), p=2, dim=-1)
    log_neg_h = torch.logsumexp(torch.stack(L.h_negatives(anchor_h, teacher, pad, tau, negatives, key_first=True)), 0)
    log_rep = L.cos(anchor_h, teacher[:, :-1]) / tau
    fore, pad_f = F.normalize(f, p=2, dim=-1), pad | no_forecast
    anchor, drop = fore[:, :-1], pad_f[:, :-1] | pad[:, 1:]
    log_f = L.cos(teacher[:, 1:], anchor) / tau
    fams_f = L.f_negatives(fore, anchor, teacher, pad, pad_f, tau, negatives, 0, args.forecast_negatives == "matched")
    return dict(anchor=anchor, keep=~drop, log_f=log_f, log_rep=log_rep, log_neg_h=log_neg_h, fams_f=fams_f)


def log_denom(fr, log_neg_h, fams_f, pos):
    """log_denom of L.contrastive_losses: the families by logsumexp (the h side first), the pooled total over the
    rows (dim 0), then the positives."""
    negs = torch.logsumexp(torch.stack([log_neg_h] + fams_f), dim=0).masked_fill(~fr["keep"], L.NEG_INF)
    total = torch.logsumexp(negs, dim=0, keepdim=True)
    return torch.logsumexp(torch.cat([pos, total.expand_as(fr["log_f"]).unsqueeze(0)]), dim=0)


def pieces(fr):
    """The term (l_joint) and its parts, each a mean over the kept anchors, and p and w_f of each anchor."""
    keep, log_f, log_rep, n_h, fams = fr["keep"], fr["log_f"], fr["log_rep"], fr["log_neg_h"], fr["fams_f"]
    pos = torch.stack([log_f, log_rep])
    log_num = torch.logsumexp(pos, dim=0)
    full = log_denom(fr, n_h, fams, pos)
    term = L.masked_mean(full - log_num, keep)
    p, w_f = torch.exp(log_num - full).detach(), torch.sigmoid(log_f - log_rep).detach()
    pull_f = -L.masked_mean((1 - p) * w_f * log_f, keep)
    pull_r = -L.masked_mean((1 - p) * (1 - w_f) * log_rep, keep)
    push_f = L.masked_mean(log_denom(fr, n_h.detach(), fams, pos.detach()), keep)
    push_h = L.masked_mean(log_denom(fr, n_h, [x.detach() for x in fams], pos.detach()), keep)
    return dict(term=term, pull_f=pull_f, pull_r=pull_r, push=term - pull_f - pull_r, push_f=push_f,
                push_h=push_h), p, w_f


def weight_numbers(weighted, push, named):
    """The norms by group of the gradient of each weighted part, of the sum of the 2 push parts and of the push
    (the term minus the pulls), and the check of the split: |g3 + g4 - g_push| / |g_push|."""
    out, kept = {}, {}
    for name, scalar in weighted.items():
        grads = grads_of(scalar, named)
        out[name] = norms(grads, named)
        if name.startswith(("3_", "4_")):
            kept[name] = grads
    g_sum = [a + b for a, b in zip(kept["3_push_f"], kept["4_push_h"])]
    g_push = grads_of(push, named)
    out["push_f_plus_h"], out["push"] = norms(g_sum, named), norms(g_push, named)
    diff = norms([a - b for a, b in zip(g_sum, g_push)], named)["all"]
    return out, diff / out["push"]["all"]


def anchor_numbers(fr, weighted, tau):
    """On the unit forecasts (anchor), over the kept anchors: the mean norm of the gradient of part 1 and of part 3,
    and the mean norm of kbar = tau x the gradient of the log sum exp of the f families. kbar: over the kept
    anchors with an f negative."""
    anchor, keep = fr["anchor"], fr["keep"]
    grad = lambda s: torch.autograd.grad(s, anchor, retain_graph=True)[0]
    pull = grad(weighted["1_pull_forecast"]).norm(dim=-1)[keep]
    push = grad(weighted["3_push_f"]).norm(dim=-1)[keep]
    lse_f = torch.logsumexp(torch.stack(fr["fams_f"]), dim=0)
    has_f = keep & torch.isfinite(lse_f)
    kbar = tau * grad(lse_f.masked_fill(~has_f, 0.0).sum()).norm(dim=-1)[has_f]
    share_f = torch.sigmoid(lse_f - fr["log_neg_h"])[keep]
    return dict(pull=float(pull.mean()), push=float(push.mean()), push_over_pull=float(push.mean() / pull.mean()),
                push_over_pull_median=float((push / pull).median()), kbar=float(kbar.mean()),
                kbar_median=float(kbar.median()), no_f_negative=int((keep & ~has_f).sum()),
                share_f=float(share_f.mean()))


def code_loss(model, batch, args, seed):
    """The loss of the code (train.latent_objective) and its terms, with the random draws of seed."""
    torch.manual_seed(seed)
    loss, terms, _ = T.latent_objective(model, *batch, None, None, args)
    names = ("l_joint", "sigreg_e", "sigreg_h", "k_f", "k_h", "negatives_f", "negatives_h")
    return float(loss), {k: float(terms[k]) for k in names}


def measure(model, batch, args, seed):
    """All the numbers of one save on one batch."""
    loss_code, terms_code = code_loss(model, batch, args, seed)
    torch.manual_seed(seed)                                  # the random draws of code_loss
    f, no_forecast, h, e, teacher, pad = forward(model, *batch)
    fr = fraction(f, h, teacher, pad, no_forecast, args)
    parts, p, w_f = pieces(fr)
    sig_e, sig_h = L.sigreg(e, pad), L.sigreg(h, pad)       # the order of latent_objective
    w = args.contrastive_weight
    weighted = {"1_pull_forecast": w * parts["pull_f"], "2_pull_representation": w * parts["pull_r"],
                "3_push_f": w * parts["push_f"], "4_push_h": w * parts["push_h"],
                "5_sigreg_e": args.sigreg_e * sig_e, "6_sigreg_h": args.sigreg_h * sig_h}
    loss_parts = float(w * parts["term"] + args.sigreg_e * sig_e + args.sigreg_h * sig_h)
    named = [(k, v) for k, v in model.named_parameters() if v.requires_grad and not k.startswith("teacher_")]
    grad, split_check = weight_numbers(weighted, w * parts["push"], named)
    keep = fr["keep"]
    return dict(anchors=int(keep.sum()), l_joint=float(parts["term"]), sigreg_e=float(sig_e), sigreg_h=float(sig_h),
                loss_parts=loss_parts, loss_code=loss_code, check_loss=abs(loss_parts - loss_code) / abs(loss_code),
                check_split=split_check, terms_code=terms_code, s_f=float((fr["log_f"] * args.tau)[keep].mean()),
                s_r=float((fr["log_rep"] * args.tau)[keep].mean()), p_mean=float(p[keep].mean()),
                w_f=float(w_f[keep].mean()), grad=grad,
                push_f_over_pull_forecaster=grad["3_push_f"]["forecaster"] / grad["1_pull_forecast"]["forecaster"],
                push_fh_over_pull_forecaster=grad["push_f_plus_h"]["forecaster"] / grad["1_pull_forecast"]["forecaster"],
                anchor=anchor_numbers(fr, weighted, args.tau))


def mean_of(records):
    """The mean over the batches of each number of the records (nested dicts)."""
    first = records[0]
    if isinstance(first, dict):
        return {k: mean_of([r[k] for r in records]) for k in first}
    return float(np.mean(records))


def fixed_batches(args, n):
    """The first n batches of the stream of the run, as pull_check.py draws them."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    stream = data.batches(args.batch_size, **shares, seed=args.seed, position=0, index=args.data_index,
                          root=args.data_root, channels=args.channels, window=args.window)
    return [next(stream) for _ in range(n)]


def run_case(args, save, fixed):
    """The numbers of one save on each fixed batch (the seed 1234 + i of pull_check.py)."""
    model, _ = T.build(args, torch.device("cpu"))
    model.load_state_dict(torch.load(save, map_location="cpu"))
    model.train()
    out = []
    for i, batch in enumerate(fixed):
        res = dict(batch=i, **measure(model, batch, args, 1234 + i))
        print(json.dumps(res), flush=True)
        out.append(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs=3, action="append", required=True, metavar=("LABEL", "FLAGS", "SAVE"))
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(a.threads)
    L.KERNELS = "torch"
    cases = [(label, flags, save, T.parse_args(flags.split() + ["--device", "cpu", "--batch-size", str(a.rows)]))
             for label, flags, save in a.case]
    for _, _, _, args in cases:
        assert [getattr(args, k) for k in DATA_ARGS] == [getattr(cases[0][3], k) for k in DATA_ARGS], "data flags"
    fixed = fixed_batches(cases[0][3], a.batches)
    result = dict(rows=a.rows, batches=a.batches, threads=a.threads, cases={})
    for label, flags, save, args in cases:
        batches = run_case(args, save, fixed)
        result["cases"][label] = dict(flags=flags, save=save, forecast_negatives=args.forecast_negatives,
                                      batches=batches, mean=mean_of([{k: v for k, v in b.items() if k != "batch"}
                                                                     for b in batches]))
        result["runtime_s"] = time.time() - t0
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
