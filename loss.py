"""The losses of the paper on the latents.

Each latent is [B, T, C, H]. ``pad`` [B, T, C] marks the patches that no term reads: the patches
with no observed value (model.patch_padding: the left padding, and with the rules of Timestral,
a patch of missing values only) and the anchors whose next patch starts the statistics of the EWMA.

- L_align: 2 - 2 cos(f_t, sg(h^T_{t+1})), at each rollout depth.
- L_rep: an InfoNCE of h_t against the teacher key h^T_t. The negative families: the other
  channels of the row (channels, xx), the other times of the series (times, hh) and each time of
  the other series (series, xs).
- The single contrastive loss: one InfoNCE fraction for each depth, with the forecast pair and
  the representation pair in the numerator (docs of the paper, Section "joint loss"), or the
  forecast pair only (train.py --representation-pair false). The negatives of the anchor h_t (the
  h side) are the families of L_rep. The negatives of the forecast f_t (the f side) are the next
  forecasts (forecasts, zy) and the other rows at the same time (rows, cross-batch): train.py
  --forecast-negatives forecasts-rows, the default. With train.py --forecast-negatives matched,
  the f side has the h families of h_{t+1} with the anchor f_t: for each negative (h_{t+1},
  h^T_x), the negative (f_t, h^T_x). An anchor with no forecast f_t, for example each anchor of a
  past covariate row of train.py --covariates, is an anchor h_t only (anchor_masks).
- SIGReg: the distance of the latents to an isotropic Gaussian, on random projections.
"""
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import kernels

NEG_INF = float("-inf")
XS_CHUNK = 8                      # the rows of one chunk of the xs family (the paper runs)
H_FAMILIES = ("channels", "times", "series")
NEGATIVES = H_FAMILIES + ("forecasts", "rows")
# the f side of the contrastive fraction (train.py --forecast-negatives)
FORECAST_NEGATIVES = ("forecasts-rows", "matched")
REP_POSITIVES = ("pair", "constant")         # the positive of L_rep (train.py --rep-positive)
# "fused": the series negatives and the sums of SIGReg run the kernels of kernels.py on a GPU, with the numbers of
# the torch code up to the float32 rounding. "torch": the torch code below. train.py --kernels sets it.
KERNELS = "fused"


def fused(*tensors):
    """True when the fused kernels run on these tensors (KERNELS, a GPU)."""
    return KERNELS == "fused" and kernels.available(*tensors)


def cos(a, b):
    return (a * b).sum(dim=-1)


def masked_mean(values, keep):
    return values.masked_fill(~keep, 0.0).sum() / keep.sum().clamp(min=1)


# ----------------------------------------------------------------------------- negative families

def xx_lse(anchor, key, pad, tau):
    """log sum exp over the other channels c' of each anchor (b, t, c)."""
    C = anchor.shape[2]
    sims = cos(anchor.unsqueeze(3), key.unsqueeze(2))
    drop = torch.eye(C, dtype=torch.bool, device=sims.device).view(1, 1, C, C)
    drop = drop | pad.unsqueeze(3) | pad.unsqueeze(2)
    return torch.logsumexp((sims / tau).masked_fill(drop, NEG_INF), dim=2)


def hh_lse(anchor, key, pad, tau, shift=0):
    """log sum exp over the other times l != t + shift of the series of each anchor t."""
    Ta, T = anchor.shape[1], key.shape[1]
    sims = torch.matmul(anchor.permute(0, 2, 1, 3), key.permute(0, 2, 3, 1))
    t_idx = torch.arange(Ta, device=sims.device).view(Ta, 1) + shift
    l_idx = torch.arange(T, device=sims.device).view(1, T)
    drop = (l_idx == t_idx).view(1, 1, Ta, T) | pad.permute(0, 2, 1).unsqueeze(2)
    return torch.logsumexp((sims / tau).masked_fill(drop, NEG_INF), dim=3).permute(0, 2, 1)


def xs_chunk_lse(anchor, src, drop, tau):
    gram = torch.matmul(anchor.unsqueeze(1), src.permute(0, 1, 3, 2).unsqueeze(0)) / tau
    return torch.logsumexp(torch.logsumexp(gram.masked_fill(drop, NEG_INF), dim=4), dim=1)


def xs_lse(anchor, key, pad, tau):
    """log sum exp over every time of the other series. The sum runs over chunks of 8 source
    rows, each under a gradient checkpoint: the full [B, B, T, T] Gram matrix never exists.
    The fused kernel (kernels.series_lse) gives these numbers with no Gram matrix, for latents of
    at most 512 dimensions. Wider latents run the torch code. At an anchor t of the padding
    (pad[:, t]), the kernel gives -inf: each loss drops this anchor."""
    if fused(anchor, key) and not key.requires_grad and anchor.shape[-1] <= kernels.BH * kernels.MAX_CHUNKS:
        return kernels.series_lse(anchor, key, pad, tau)
    anchor = anchor.permute(0, 2, 1, 3).contiguous()
    src = key.permute(0, 2, 1, 3).contiguous()
    src_pad = pad.permute(0, 2, 1)
    B, C, T = src_pad.shape
    rows = torch.arange(B, device=anchor.device)
    run = None
    for s in range(0, B, XS_CHUNK):
        e = min(s + XS_CHUNK, B)
        same = (rows.view(B, 1) == rows[s:e].view(1, e - s)).view(B, e - s, 1, 1, 1)
        drop = same | src_pad[s:e].reshape(1, e - s, C, 1, T)
        lse = checkpoint(xs_chunk_lse, anchor, src[s:e], drop, tau, use_reentrant=False)
        run = lse if run is None else torch.logsumexp(torch.stack([run, lse], dim=0), dim=0)
    return run.permute(0, 2, 1)


def zy_lse(zy, anchor, drop, tau):
    """log sum exp over the next forecasts f_{t+1, c'} of each anchor f_t."""
    sims = cos(zy.unsqueeze(3), anchor.unsqueeze(2))
    return torch.logsumexp((sims / tau).masked_fill(drop.unsqueeze(3), NEG_INF), dim=2)


def cross_batch_lse(anchor, key, drop, tau):
    """log sum exp over the keys of the other rows at the time of the anchor."""
    B = anchor.shape[0]
    sims = torch.matmul(anchor.permute(1, 2, 0, 3), key.permute(1, 2, 0, 3).transpose(-2, -1)
                        ).permute(2, 3, 0, 1).contiguous()
    drop = torch.eye(B, dtype=torch.bool, device=sims.device).view(B, B, 1, 1) | drop.unsqueeze(0)
    return torch.logsumexp((sims / tau).masked_fill(drop, NEG_INF), dim=1)


def h_negatives(anchor, key, pad, tau, negatives, key_first=False, shift=0):
    """The kept h families of each anchor t = 0 .. Ta-1 of anchor [B, Ta, C, H], with the keys of time t + shift: a list
    of [B, Ta, C]. The anchors h_t: Ta = T-1, shift 0. The f side of --forecast-negatives matched (f_negatives): the
    anchors f_t, shift 1 + the depth."""
    Ta, out = anchor.shape[1], []
    pad_x, key_x = pad[:, shift:shift + Ta], key[:, shift:shift + Ta]
    if "channels" in negatives:
        a, k = (key_x, anchor) if key_first else (anchor, key_x)
        out.append(xx_lse(a, k, pad_x, tau))
    if "times" in negatives:
        out.append(hh_lse(anchor, key, pad, tau, shift))
    if "series" in negatives:
        out.append(xs_lse(anchor, key, pad, tau))
    return out


def f_negatives(fore, anchor, key, pad, pad_f, tau, negatives, depth=0, matched=False):
    """The kept f families of each anchor f_t of depth j, t = 0 .. T-2-j: a list of [B, T-1-j, C]. ``fore`` [B, T-j, C,
    H]: the unit forecasts of depth j. ``anchor``: fore[:, :-1], the view of the forecast pair of the caller (one view:
    the backward sums its gradients in the order of the paper code). ``key`` [B, T, C, H]: the unit keys of the
    teacher. ``pad_f`` [B, T-j, C]: pad and the anchors with no forecast. forecasts-rows (the default): the next
    forecasts f_{t+1} (forecasts) and the keys h^T_{t+1+j} of the other rows (rows). ``matched`` (train.py
    --forecast-negatives matched): the h families of h_{t+1+j} with the anchor f_t, thus the positive key
    h^T_{t+1+j} is out. The keys of rows are in its series family, and the forecasts are no h,h pair: thus it has no
    forecasts and no rows family."""
    out = []
    if matched:
        return h_negatives(anchor, key, pad, tau, negatives, key_first=True, shift=1 + depth)
    if "forecasts" in negatives:
        out.append(zy_lse(fore[:, 1:], anchor, pad_f[:, 1:], tau))
    if "rows" in negatives:
        out.append(cross_batch_lse(anchor, key[:, 1 + depth:], pad[:, 1 + depth:], tau))
    return out


# ----------------------------------------------------------------------------- the terms

def rep_loss(h, teacher, pad, tau=1.0, negatives=NEGATIVES, positive="pair"):
    """L_rep: each anchor h_t against its teacher key h^T_t. The denominator pools the negatives
    of every real anchor at (t, c) over the rows of the batch. ``positive`` (train.py --rep-positive):
    "pair", the cosine of the pair (h_t, h^T_t), or "constant", the cosine 1 with no gradient. Thus
    the constant mode gives log(e^(1/tau) + the negatives) - 1/tau: it pushes the negatives only."""
    h, key = F.normalize(h, p=2, dim=-1), F.normalize(teacher, p=2, dim=-1)
    anchor, pad_x = h[:, :-1], pad[:, :-1]
    negs = torch.stack(h_negatives(anchor, key, pad, tau, negatives))
    per_anchor = torch.logsumexp(negs, dim=0).masked_fill(pad_x, NEG_INF)
    total = torch.logsumexp(per_anchor, dim=0, keepdim=True)
    if positive == "constant":
        log_pos = anchor.new_full(anchor.shape[:-1], 1.0 / tau)
    else:
        log_pos = cos(anchor, key[:, :-1]) / tau
    denom = torch.logsumexp(torch.stack([log_pos, total.expand_as(log_pos)], dim=0), dim=0)
    return masked_mean(denom - log_pos, ~pad_x)


def align_loss(f, teacher, pad, stop_gradient=True):
    """L_align of one depth: f [B, L, C, H] against the teacher h of the next patch. ``stop_gradient`` False (train.py
    --teacher none): ``teacher`` is the student h, and the gradient also goes into it."""
    f, target = F.normalize(f, p=2, dim=-1), F.normalize(teacher, p=2, dim=-1)
    target = target[:, 1:].detach() if stop_gradient else target[:, 1:]
    return masked_mean(2.0 - 2.0 * cos(f[:, :-1], target), ~pad[:, :-1])


def anchor_masks(pad, no_forecast=None, depth=0):
    """(keep_f, keep_h), each [B, T-1-depth, C]: the anchors t of the fraction of a depth. keep_h: the anchors h_t,
    real at t and at t + 1 + depth. keep_f: the anchors f_t, the anchors h_t with a forecast f_t (``no_forecast`` [B,
    T, C], or None). Thus a past covariate row of train.py --covariates, with no forecast, is an anchor h_t only. With
    no forecast in a real anchor, the 2 masks are equal."""
    T = pad.shape[1] - depth
    keep_h = ~(pad[:, :T - 1] | pad[:, 1 + depth:])
    return (keep_h if no_forecast is None else keep_h & ~no_forecast[:, :T - 1]), keep_h


def masked_terms(terms, keep):
    """The log terms [B, T-1, C] of one side of the fraction (a positive pair, or the log sum exp of a family of the
    negatives), each at -inf out of the anchors of the side (``keep``). The mask comes before each log sum exp: thus an
    anchor out of the side gets the gradient 0, and not NaN."""
    return [n.masked_fill(~keep, NEG_INF) for n in terms]


def contrastive_losses(f, h, teacher, rollout, pad, tau=0.3, negatives=NEGATIVES, no_forecast=None, rep_pair=True,
                       return_floor=False, matched=False):
    """The single contrastive loss: [L_0, .., L_k], one fraction for each depth. The positives: the forecast pair
    (f^(j)_t, h^T_{t+1+j}) of an anchor f_t and, if ``rep_pair``, the representation pair (h_t, h^T_t) of an anchor
    h_t. The negatives: the kept families of NEGATIVES, of the h side (h_negatives) of the anchors h_t and of the f
    side (f_negatives, ``matched``) of the anchors f_t. ``no_forecast`` [B, T, C]: the anchors t with no forecast f_t,
    for an f with no rollout (the query tokens), or None: such an anchor is an anchor h_t only (anchor_masks). The mean
    reads the anchors f_t, and with ``rep_pair`` the anchors h_t. ``return_floor``: also return the floor of L_0 and
    its negatives part (floor_parts)."""
    anchor_h = F.normalize(h, p=2, dim=-1)[:, :-1]
    teacher = F.normalize(teacher.detach(), p=2, dim=-1)
    negs_h = h_negatives(anchor_h, teacher, pad, tau, negatives, key_first=True)
    log_rep = cos(anchor_h, teacher[:, :-1]) / tau if rep_pair else None
    log_neg_h = [torch.logsumexp(torch.stack(negs_h), dim=0)] if negs_h else []
    copies = []
    for j, f_j in enumerate([f] + list(rollout)):
        T = f_j.shape[1] - j
        fore, key = F.normalize(f_j if j == 0 else f_j[:, :T], p=2, dim=-1), teacher[:, j:]
        pad_f = pad[:, :T] if no_forecast is None else pad[:, :T] | no_forecast
        keep_f, keep_h = anchor_masks(pad, no_forecast, j)
        anchor = fore[:, :-1]
        steps = anchor.shape[1]
        log_f = cos(key[:, 1:], anchor) / tau
        reps = [log_rep[:, :steps]] if rep_pair else []
        pos = torch.stack(masked_terms([log_f], keep_f) + masked_terms(reps, keep_h))
        sides = (f_negatives(fore, anchor, teacher, pad, pad_f, tau, negatives, j, matched),
                 [n[:, :steps] for n in log_neg_h])
        negs = torch.logsumexp(torch.stack(masked_terms(sides[1], keep_h) + masked_terms(sides[0], keep_f)), dim=0)
        total = torch.logsumexp(negs, dim=0, keepdim=True)
        log_denom = torch.logsumexp(torch.cat([pos, total.expand_as(log_f).unsqueeze(0)]), dim=0)
        copies.append(masked_mean(log_denom - torch.logsumexp(pos, dim=0), keep_h if rep_pair else keep_f))
        if j == 0 and return_floor:
            counts = negative_counts(pad, pad_f, negatives, matched)
            positives = keep_f.long() + keep_h.long() if rep_pair else keep_f.long()
            floor = floor_parts(log_denom, (keep_f, keep_h), counts, sides, positives, tau)
    return (copies, floor) if return_floor else copies


def negative_counts(pad, pad_f, negatives=NEGATIVES, matched=False):
    """(the f side, the h side), each [B, T-1, C]: the count of the negatives of each anchor t of the fraction of depth
    0, in the kept families, with the masks of f_negatives (``matched``) and h_negatives (key_first). ``pad_f``: pad and
    the anchors with no forecast. The counts come from the masks only, thus the GPU does almost no work and no step
    waits for it."""
    real, real_f = (~pad).long(), (~pad_f).long()
    times = real.sum(1, keepdim=True)      # [B, 1, C]: the real times of each series
    count_h = h_counts(real[:, :-1], times, negatives)
    if matched:
        return h_counts(real[:, 1:], times, negatives), count_h
    count_f = torch.zeros_like(count_h)
    if "forecasts" in negatives:
        count_f = count_f + real_f[:, 1:].sum(2, keepdim=True)
    if "rows" in negatives:
        count_f = count_f + real[:, 1:].sum(0, keepdim=True) - real[:, 1:]
    return count_f, count_h


def h_counts(real_x, times, negatives):
    """[B, T-1, C]: the count of the h families of each anchor. ``real_x``: the real keys at the time of the keys of
    the anchor (h_t: t, the matched f_t: t + 1). ``times`` [B, 1, C]: the real times of each series."""
    count = torch.zeros_like(real_x)
    if "channels" in negatives:
        count = count + real_x * (real_x.sum(2, keepdim=True) - 1)
    if "times" in negatives:
        count = count + times - real_x
    if "series" in negatives:
        count = count + times.sum(0, keepdim=True) - times
    return count


def floor_parts(log_denom, keeps, counts, sides, positives, tau):
    """The parts of the negatives of a fraction, for the losses CSV only (no gradient). ``keeps``: (keep_f, keep_h) of
    anchor_masks, the anchors of the f side and of the h side. K: the count of the negatives of an anchor, the sum of
    ``counts`` (negative_counts: the f side and the h side) over the anchors of each side at its time and channel, as
    the denominator pools them. P: ``positives`` [B, T-1, C], the count of the positive pairs of each anchor, 1 or 2,
    and 0 for an anchor out of the mean. l_floor: the mean of the fraction with each positive pair at cosine 1 and each
    negative at cosine 0, log(1 + K e^(-1/tau) / P). gap_negatives: the mean of log_denom - log(P e^(1/tau) + K), the
    negatives above the floor. Thus the fraction is l_floor + gap_negatives + the gap of the numerator to its maximum
    (gap_forecast + gap_latent of positive_parts). k_f and k_h: the means of the pooled counts of the 2 sides, thus K =
    k_f + k_h. negatives_f and negatives_h: l_floor + gap_negatives, split by the share of each side in the pooled sum
    of the negatives. ``sides``: the log sum exp of the families of each side (f_negatives, h_negatives)."""
    with torch.no_grad():
        keep, two, dtype = positives > 0, positives > 1, log_denom.dtype
        pooled = [(c * k).sum(0, keepdim=True) for c, k in zip(counts, keeps)]
        # The constants of P = 1 and P = 2 are Python floats, as with one P for all the anchors: thus the same bits
        scale = torch.where(two, math.exp(-1 / tau) / 2, math.exp(-1 / tau)).to(dtype)
        log_max = torch.where(two, 1 / tau + math.log(2), 1 / tau).to(dtype)        # log(P e^(1/tau))
        floor = torch.log1p((pooled[0] + pooled[1]).to(dtype) * scale)
        above = log_denom - log_max - floor
        n_f, n_h = (side_lse(s, k, log_denom) for s, k in zip(sides, keeps))
        share_f = torch.sigmoid((n_f - n_h).nan_to_num(0.0))      # N_f / N of each time and channel. No negative: 1/2
        whole = floor + above                                    # l_floor + gap_negatives of each anchor
        k_f, k_h = (c.to(dtype).expand_as(keep) for c in pooled)
        return {"l_floor": masked_mean(floor, keep), "gap_negatives": masked_mean(above, keep),
                "k_f": masked_mean(k_f, keep), "k_h": masked_mean(k_h, keep),
                "negatives_f": masked_mean(share_f * whole, keep),
                "negatives_h": masked_mean((1 - share_f) * whole, keep)}


def side_lse(families, keep, like):
    """[1, T-1, C]: the log of the sum of the negatives of one side (the log sum exp of its families, each in the shape
    of ``like``), over the kept anchors of each time and channel. No family: -inf."""
    lse = torch.logsumexp(torch.stack(families), dim=0) if families else torch.full_like(like, NEG_INF)
    return torch.logsumexp(lse.masked_fill(~keep, NEG_INF), dim=0, keepdim=True)


def positive_parts(f, h, teacher, pad, tau, no_forecast=None, rep_pair=True):
    """The 2 positive pairs of the contrastive fraction with no rollout, for the losses CSV only (no
    gradient). The anchors and the masks are those of contrastive_losses (anchor_masks). cos_forecast: the
    mean cosine s_f of the forecast pair of the anchors f_t. cos_latent: the mean cosine s_r of the
    representation pair of the anchors h_t. gap_forecast + gap_latent = the mean of log(2 e^(1/tau)) -
    log(e^(s_f/tau) + e^(s_r/tau)): the gap of the numerator to its maximum, both cosines at 1. The 2 gaps
    split it along the straight path from (s_f, s_r) to (1, 1): on it, the share of the forecast pair in the
    numerator has the mean (softplus(a) - log 2) / a, a = (s_f - s_r) / tau. An anchor h_t with no forecast
    has the representation pair only: its gap is (1 - s_r) / tau, all in gap_latent. With no representation
    pair (``rep_pair`` False), the mean reads the anchors f_t, and the numerator is e^(s_f/tau): gap_forecast
    = (1 - s_f) / tau and gap_latent = 0."""
    with torch.no_grad():
        anchor_h, key = F.normalize(h, p=2, dim=-1)[:, :-1], F.normalize(teacher, p=2, dim=-1)
        fore = F.normalize(f, p=2, dim=-1)[:, :-1]
        keep_f, keep_h = anchor_masks(pad, no_forecast)
        s_f, s_r = cos(key[:, 1:], fore).float(), cos(anchor_h, key[:, :-1]).float()
        parts = {"cos_forecast": masked_mean(s_f, keep_f), "cos_latent": masked_mean(s_r, keep_h)}
        if rep_pair:
            a = (s_f - s_r) / tau
            small = a.abs() < 1e-3                          # the series 1/2 + a/8 - a^3/192: below the fp32 rounding
            a_safe = torch.where(small, torch.ones_like(a), a)
            share = torch.where(small, 0.5 + a / 8, (F.softplus(a_safe) - math.log(2)) / a_safe)
            share = share.masked_fill(~keep_f, 0.0)          # an anchor h_t only: no forecast pair
            gaps, keep = ((1 - s_f) / tau * share, (1 - s_r) / tau * (1 - share)), keep_h
        else:
            gaps, keep = ((1 - s_f) / tau, torch.zeros_like(s_r)), keep_f
        return {**parts, "gap_forecast": masked_mean(gaps[0], keep), "gap_latent": masked_mean(gaps[1], keep)}


def projections(z, M=1024):
    """[M, K]: M random directions of the norm 1 for the latents z [..., K], the projections of SIGReg. One draw of the
    generator of the device of z."""
    return F.normalize(torch.randn(M, z.shape[-1], device=z.device, dtype=z.dtype), p=2, dim=-1)


def ecf_knots(K, knots, like, variance=1.0):
    """(sigma2, step, omega) of SIGReg at the scale 1 / sqrt(K): the variance variance / K of the target
    N(0, variance/K), the distance of 2 knots, and the knots [knots] from -6 / sqrt(sigma2) to 6 / sqrt(sigma2), in the
    dtype of ``like``."""
    sigma2 = variance / K
    W = 6.0 / math.sqrt(sigma2)
    return sigma2, 2.0 * W / (knots - 1), torch.linspace(-W, W, knots, device=like.device, dtype=like.dtype)


def ecf_distance(phi_re, phi_im, sigma2, omega, step):
    """[...]: the distance of each characteristic function (phi_re, phi_im) [..., knots] at the knots ``omega`` to that
    of N(0, sigma2): the integral of the squared difference, with the trapezoid weights of the distance ``step``."""
    integrand = (phi_re - torch.exp(-0.5 * sigma2 * omega.pow(2))).pow(2) + phi_im.pow(2)
    knots = omega.shape[0]
    knot = torch.arange(knots, device=omega.device)   # the trapezoid weights, with no copy from the CPU
    trap = torch.where((knot == 0) | (knot == knots - 1), omega.new_full((), 0.5 * step), omega.new_full((), step))
    return (integrand * trap).sum(dim=-1)


def sigreg(z, pad, M=1024, knots=17, chunk=2048, a=None):
    """SIGReg of the real latents z [B, T, C, K] at the scale 1 / sqrt(K): the distance of the
    characteristic function of M random projections to that of N(0, 1/K). ``a`` [M, K]: the
    projections (None: a new draw of ``projections``). The fused kernel (kernels.ecf) reads all the
    latents, with the weight 0 for the padding: thus no step waits for the count of the real latents."""
    K = z.shape[-1]
    keep = (~pad).reshape(-1) if fused(z) else None
    if keep is None:
        z = ((1.0 / math.sqrt(K)) * z[~pad]).reshape(-1, K)
        N = z.shape[0]
    else:
        z = (1.0 / math.sqrt(K)) * z.reshape(-1, K)
        N = keep.sum()
    a = projections(z, M) if a is None else a
    s = a @ z.t()
    sigma2, h, omega = ecf_knots(K, knots, z)     # h: the distance of 2 knots

    def phi(s_chunk, omega):
        ws = s_chunk.unsqueeze(-1) * omega
        return torch.cos(ws).sum(dim=1), torch.sin(ws).sum(dim=1)

    if keep is None:
        phi_re, phi_im = z.new_zeros(a.shape[0], knots), z.new_zeros(a.shape[0], knots)
        for start in range(0, N, chunk):
            re, im = checkpoint(phi, s[:, start:start + chunk], omega, use_reentrant=False)
            phi_re, phi_im = phi_re + re, phi_im + im
    else:
        phi_re, phi_im = kernels.ecf(s, h, knots, keep)
    return ecf_distance(phi_re / N, phi_im / N, sigma2, omega, h).mean()


def group_sums(s, keep, omega, chunk=2048):
    """(the sums of cos(s w) and of sin(s w) over the kept latents of each group), each [G, M, knots]: s [G, M, n], keep
    [G, n] and the knots w (``omega``). The latents run in chunks of about ``chunk`` latents of all the groups, each
    under a gradient checkpoint: the [G, M, n, knots] tensor never exists."""
    G, M, n = s.shape
    weight = keep.to(s.dtype)
    re, im = s.new_zeros(G, M, omega.shape[0]), s.new_zeros(G, M, omega.shape[0])

    def phi(s_chunk, w_chunk, omega):
        ws = s_chunk.unsqueeze(-1) * omega                  # [G, M, latents, knots]
        w = w_chunk[:, None, :, None]                         # 1 for a real latent, 0 for the padding
        return (torch.cos(ws) * w).sum(dim=2), (torch.sin(ws) * w).sum(dim=2)

    span = max(1, chunk // G)
    for start in range(0, n, span):
        c_re, c_im = checkpoint(phi, s[:, :, start:start + span], weight[:, start:start + span], omega,
                                use_reentrant=False)
        re, im = re + c_re, im + c_im
    return re, im


def kernel_sums_by_group(s, step, knots, keep):
    """The sums of group_sums with the fused kernel: one call of kernels.ecf for each group."""
    sums = [kernels.ecf(s_g, step, knots, keep_g) for s_g, keep_g in zip(s, keep)]
    return tuple(torch.stack(part) for part in zip(*sums))


def kernel_sums_in_one_call(s, step, knots, keep):
    """The sums of group_sums with one call of the fused kernel. Its rows are the M directions of each group, and it
    reads all the latents. A padded latent has s = 0 (group_sigreg), thus it adds cos 0 = 1 at each knot and sin 0 = 0.
    The sums take out 1 for each padded latent."""
    G, M, n = s.shape
    re, im = kernels.ecf(s.reshape(G * M, n), step, knots)
    padded = (n - keep.sum(dim=1)).to(re.dtype).view(G, 1, 1)
    return re.view(G, M, -1) - padded, im.view(G, M, -1)


def group_sigreg(groups, keep, M, knots, chunk, a, kernel_sums, variance=1.0):
    """SIGReg of groups of latents, groups [G, n, K] with the real latents keep [G, n]. Each group gives the statistic
    of sigreg over its real latents. The term is the mean of the statistics over the groups with 2 real latents or more.
    A group with less has no term. All the groups read the projections ``a`` [M, K] (None: a new draw). On a GPU, the
    function kernel_sums gives the sums of the fused kernel. The torch code sums the latents in chunks (group_sums). No
    step waits for the count of the real latents. ``variance``: the target is N(0, variance/K) (ecf_knots)."""
    K = groups.shape[-1]
    groups = groups.masked_fill(~keep[..., None], 0.0)                  # a padded NaN reads 0
    a = projections(groups, M) if a is None else a
    s = torch.matmul(a, ((1.0 / math.sqrt(K)) * groups).transpose(1, 2))    # [G, M, n]
    sigma2, step, omega = ecf_knots(K, knots, groups, variance)
    phi_re, phi_im = kernel_sums(s, step, knots, keep) if fused(groups) else group_sums(s, keep, omega, chunk)
    count = keep.sum(dim=1).to(groups.dtype)
    n = count.clamp(min=1.0).view(-1, 1, 1)
    return masked_mean(ecf_distance(phi_re / n, phi_im / n, sigma2, omega, step).mean(dim=-1), count >= 2)


def sigreg_time(z, pad, M=1024, knots=17, chunk=2048, a=None):
    """SIGReg on the time axis (train.py --sigreg-t): one group for each row and channel (b, c), with the latents
    z[b, :, c] [T, K] (group_sigreg). The fused kernel runs one call for each row."""
    B, T, C, K = z.shape
    keep = ~pad.permute(0, 2, 1).reshape(B * C, T)
    rows = z.permute(0, 2, 1, 3).reshape(B * C, T, K)
    return group_sigreg(rows, keep, M, knots, chunk, a, kernel_sums_by_group)


def sigreg_batch(z, pad, M=1024, knots=17, chunk=2048, a=None, variance=1.0):
    """SIGReg on the batch axis (train.py --sigreg-batch): one group for each patch t, with the latents z[:, t, :]
    [B × C, K] of all the rows and channels of the batch (group_sigreg). The fused kernel runs one call for all the
    patches. ``variance``: the target is N(0, variance/K) (train.py --sigreg-residual)."""
    B, T, C, K = z.shape
    keep = ~pad.permute(1, 0, 2).reshape(T, B * C)
    patches = z.permute(1, 0, 2, 3).reshape(T, B * C, K)
    return group_sigreg(patches, keep, M, knots, chunk, a, kernel_sums_in_one_call, variance)


QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def pinball(predicted, target, keep, levels=QUANTILES):
    """The quantile loss of the levels (the 9 levels of the paper) over the kept target values.
    predicted: (..., Q, P), target and keep: (..., P)."""
    err = target.unsqueeze(-2) - predicted
    q = predicted.new_tensor(list(levels)).view(*([1] * (predicted.dim() - 2)), -1, 1)
    loss = torch.maximum(q * err, (q - 1) * err)
    w = keep.unsqueeze(-2).to(loss.dtype)
    return (loss * w).sum() / (w.sum() * loss.shape[-2]).clamp(min=1.0)
