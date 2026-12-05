"""The contrastive fraction against a loop over its anchors (#513, implement brief round 8): the fraction with no
representation pair, and the 2 parts of the negatives in the losses CSV.

The fraction of an anchor is log(num + N) - log(num). num: e^(s_f / tau) of the forecast pair, plus e^(s_r / tau) of
the representation pair (not with --representation-pair false). N: the terms e^(s / tau) of the negatives of each kept
anchor of the batch at the same time t and channel c. Thus K, the count of the negatives of an anchor, is the sum of the
counts of these anchors. The losses CSV splits the mean of the fraction into 4 parts, with P the count of the positive
pairs:
- l_floor: the fraction with each positive pair at cosine 1 and each negative at cosine 0, log(1 + K e^(-1/tau) / P).
- gap_forecast + gap_latent: log(P e^(1/tau)) - log(num), the gap of the numerator to its maximum.
- gap_negatives: log(num + N) - log(P e^(1/tau) + K), the negatives above the floor.
Thus l_joint = l_floor + gap_forecast + gap_latent + gap_negatives. The count K is that of k_count.py (cf#513): with all
vectors 0, each cosine is 0, thus each term of the fraction is e^0 = 1.
"""
import itertools
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loss as L  # noqa: E402

TAU = 0.7


def batch(B=3, T=7, C=2, H=8):
    """(f, h, teacher, f1, pad, no_forecast): random latents. The left padding: 2 patches of row 0, and 1 patch of
    channel 1 of row 2. The anchors with no forecast: the last patch (as the query tokens), and 2 others."""
    g = torch.Generator().manual_seed(0)
    f, h, teacher, f1 = (torch.randn(B, T, C, H, generator=g) for _ in range(4))
    pad, no_forecast = torch.zeros(B, T, C, dtype=torch.bool), torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :2], pad[2, :1, 1] = True, True
    no_forecast[1, 3, 0], no_forecast[2, 4, 1], no_forecast[:, -1] = True, True, True
    return f, h, teacher, f1, pad, no_forecast


def loop(f, h, teacher, pad, rep_pair, j=0, no_forecast=None):
    """The values of each kept anchor (b, t, c) of depth j: its fraction, its floor, its negatives part and the cosines
    s_f and s_r. Each anchor lists its negatives, family by family. f: the forecasts of depth j."""
    unit = lambda x: F.normalize(x.double(), dim=-1)
    f, h, key = unit(f), unit(h), unit(teacher)
    B, T, C, _ = h.shape
    real = ~pad
    real_f = real[:, :T - j] if no_forecast is None else real & ~no_forecast
    term = lambda a, b: float(torch.exp(a @ b / TAU))

    def negatives(b, t, c):
        """The terms of the families channels, times, series, forecasts and rows of anchor (b, t, c)."""
        out = [term(h[b, t, c], key[b, t, d]) for d in range(C) if d != c and real[b, t, d]]
        out += [term(h[b, t, c], key[b, l, c]) for l in range(T) if l != t and real[b, l, c]]
        out += [term(h[b, t, c], key[o, l, c]) for o in range(B) for l in range(T) if o != b and real[o, l, c]]
        out += [term(f[b, t, c], f[b, t + 1, d]) for d in range(C) if real_f[b, t + 1, d]]
        out += [term(f[b, t, c], key[o, t + 1 + j, c]) for o in range(B) if o != b and real[o, t + 1 + j, c]]
        return out

    anchors = [(b, t, c) for b, t, c in itertools.product(range(B), range(T - 1 - j), range(C))
               if real_f[b, t, c] and real[b, t + 1 + j, c]]
    pooled = {}
    for b, t, c in anchors:
        n, k = pooled.get((t, c), (0.0, 0))
        negs = negatives(b, t, c)
        pooled[t, c] = (n + sum(negs), k + len(negs))
    P = 2 if rep_pair else 1
    out = {"loss": [], "floor": [], "negatives": [], "s_f": [], "s_r": []}
    for b, t, c in anchors:
        n, k = pooled[t, c]
        s_f, s_r = float(f[b, t, c] @ key[b, t + 1 + j, c]), float(h[b, t, c] @ key[b, t, c])
        num = math.exp(s_f / TAU) + (math.exp(s_r / TAU) if rep_pair else 0.0)
        out["loss"].append(math.log(num + n) - math.log(num))
        out["floor"].append(math.log1p(k * math.exp(-1 / TAU) / P))
        out["negatives"].append(math.log(num + n) - math.log(P * math.exp(1 / TAU) + k))
        out["s_f"].append(s_f)
        out["s_r"].append(s_r)
    return {name: torch.tensor(values, dtype=torch.float64) for name, values in out.items()}


def mean(values):
    return values.mean().float()


@pytest.mark.parametrize("rep_pair", [True, False])
@pytest.mark.parametrize("layout", ["rollout", "query tokens"])
def test_the_fraction_and_its_parts_against_a_loop_over_the_anchors(layout, rep_pair):
    # rollout: our forecaster, with the depths 0 and 1. query tokens: one depth, and anchors with no forecast.
    f, h, teacher, f1, pad, no_forecast = batch()
    rollout, no_forecast = ([f1], None) if layout == "rollout" else ([], no_forecast)
    losses, parts = L.contrastive_losses(f, h, teacher, rollout, pad, TAU, L.NEGATIVES, no_forecast, rep_pair,
                                         return_floor=True)
    for j, f_j in enumerate([f] + rollout):
        torch.testing.assert_close(losses[j], mean(loop(f_j, h, teacher, pad, rep_pair, j, no_forecast)["loss"]))
    ref = loop(f, h, teacher, pad, rep_pair, 0, no_forecast)
    parts.update(L.positive_parts(f, h, teacher, pad, TAU, no_forecast, rep_pair))
    torch.testing.assert_close(parts["l_floor"], mean(ref["floor"]))
    torch.testing.assert_close(parts["gap_negatives"], mean(ref["negatives"]))
    torch.testing.assert_close(parts["cos_forecast"], mean(ref["s_f"]))
    torch.testing.assert_close(parts["cos_latent"], mean(ref["s_r"]))   # also with no representation pair
    if rep_pair:
        gaps = math.log(2) + 1 / TAU - torch.logaddexp(ref["s_f"] / TAU, ref["s_r"] / TAU)
        torch.testing.assert_close(parts["gap_forecast"] + parts["gap_latent"], mean(gaps))
    else:   # the numerator is e^(s_f / tau): no gap of the representation pair
        torch.testing.assert_close(parts["gap_forecast"], mean((1 - ref["s_f"]) / TAU))
        assert float(parts["gap_latent"]) == 0.0
    total = parts["l_floor"] + parts["gap_forecast"] + parts["gap_latent"] + parts["gap_negatives"]
    torch.testing.assert_close(total, losses[0])


@pytest.mark.parametrize("negatives", [L.NEGATIVES, ("times", "rows")])
def test_the_count_of_the_negatives_is_that_of_zero_vectors(negatives):
    # k_count.py: with all vectors 0, each term of a family is e^0 = 1, thus the log sum exp of the kept families of an
    # anchor is the log of the count of its negatives. The fraction of an anchor is then log(P + K) - log(P).
    _, _, _, _, pad, no_forecast = batch()
    zero, pad_f = torch.zeros(*pad.shape, 4), pad | no_forecast
    families = L.h_negatives(zero[:, :-1], zero, pad, TAU, negatives, key_first=True)
    if "forecasts" in negatives:
        families.append(L.zy_lse(zero[:, 1:], zero[:, :-1], pad_f[:, 1:], TAU))
    if "rows" in negatives:
        families.append(L.cross_batch_lse(zero[:, :-1], zero[:, 1:], pad[:, 1:], TAU))
    counts = L.negative_counts(pad, pad_f, negatives)
    assert torch.equal(counts, torch.logsumexp(torch.stack(families), dim=0).exp().round().long())
    keep = ~(pad_f[:, :-1] | pad[:, 1:])
    pooled = (counts * keep).sum(0, keepdim=True).expand_as(keep)[keep].double()   # K of each kept anchor
    for rep_pair, P in ((True, 2), (False, 1)):
        losses, parts = L.contrastive_losses(zero, zero, zero, [], pad, TAU, negatives, no_forecast, rep_pair,
                                             return_floor=True)
        torch.testing.assert_close(losses[0], mean(torch.log1p(pooled / P)))
        torch.testing.assert_close(parts["l_floor"], mean(torch.log1p(pooled * math.exp(-1 / TAU) / P)))
