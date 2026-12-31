"""The contrastive fraction against a loop over its anchors (#513, implement brief rounds 8 and 10): the fraction with
no representation pair, the fraction with the matched negatives of the forecast, the anchors with no forecast (#518),
and the parts of the negatives in the losses CSV.

An anchor h_t has a real patch at t and at t + 1 + j (the depth j). An anchor f_t is an anchor h_t with a forecast f_t.
Thus an anchor with no forecast, for example each anchor of a past covariate row of --covariates, is an anchor h_t only.
The fraction of an anchor is log(num + N) - log(num). num: e^(s_f / tau) of the forecast pair of an anchor f_t, plus
e^(s_r / tau) of the representation pair (not with --representation-pair false). N: the terms e^(s / tau) of the
negatives of all the anchors of the batch at the same time t and channel c. The negatives have 2 sides. The h side: the
families of each anchor h_t. The f side: the families of each anchor f_t, the next forecasts and the other rows
(forecasts-rows), or for each negative (h_{t+1}, h^T_x) of the h side the negative (f_t, h^T_x) (matched). Thus K, the
count of the negatives of an anchor, is the sum of the counts of these anchors, and K = K_f + K_h. The mean reads the
anchors f_t, and with the representation pair the anchors h_t. The losses CSV splits the mean of the fraction into 4
parts, with P the count of the positive pairs of an anchor:
- l_floor: the fraction with each positive pair at cosine 1 and each negative at cosine 0, log(1 + K e^(-1/tau) / P).
- gap_forecast + gap_latent: log(P e^(1/tau)) - log(num), the gap of the numerator to its maximum.
- gap_negatives: log(num + N) - log(P e^(1/tau) + K), the negatives above the floor.
Thus l_joint = l_floor + gap_forecast + gap_latent + gap_negatives. negatives_f and negatives_h split l_floor +
gap_negatives by the shares N_f / N and N_h / N of the 2 sides. The count K is that of k_count.py (cf#513): with all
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
import train  # noqa: E402

TAU = 0.7
# The parts of the losses CSV and their names in the values of loop.
PARTS = {"l_floor": "floor", "gap_negatives": "negatives", "cos_forecast": "s_f", "cos_latent": "s_r", "k_f": "k_f",
         "k_h": "k_h", "negatives_f": "negatives_f", "negatives_h": "negatives_h"}


def batch(B=3, T=7, C=2, H=8, covariate=False):
    """(f, h, teacher, f1, pad, no_forecast): random latents. The left padding: 2 patches of row 0, and 1 patch of
    channel 1 of row 2. The anchors with no forecast: the last patch (as the query tokens), and 2 others. ``covariate``:
    also each patch of row 1, as a past covariate row of --covariates."""
    g = torch.Generator().manual_seed(0)
    f, h, teacher, f1 = (torch.randn(B, T, C, H, generator=g) for _ in range(4))
    pad, no_forecast = torch.zeros(B, T, C, dtype=torch.bool), torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :2], pad[2, :1, 1] = True, True
    no_forecast[1, 3, 0], no_forecast[2, 4, 1], no_forecast[:, -1] = True, True, True
    no_forecast[1] |= covariate
    return f, h, teacher, f1, pad, no_forecast


def loop(f, h, teacher, pad, rep_pair, j=0, no_forecast=None, matched=False):
    """The values of the anchors of depth j. For each anchor of the mean: its fraction, its floor, its negatives part,
    its gap of the numerator, and the f side and the h side of its pooled count and of its negatives part. Also the
    cosines s_f of the anchors f_t and s_r of the anchors h_t. Each anchor lists its negatives, side by side and family
    by family. f: the forecasts of depth j."""
    unit = lambda x: Grid(F.normalize(x.double(), dim=-1))
    f, h, key = unit(f), unit(h), unit(teacher)
    B, T, C = pad.shape
    real = ~pad
    real_f = Grid(real[:, :T - j] if no_forecast is None else real & ~no_forecast)
    real = Grid(real)
    term = lambda a, b: math.exp(dot(a, b) / TAU)

    def h_side(anchor, b, t, c):
        """The terms of the families channels, times and series of an anchor of row b and channel c, with the keys of
        time t."""
        out = [term(anchor, key[b, t, d]) for d in range(C) if d != c and real[b, t, d]]
        out += [term(anchor, key[b, l, c]) for l in range(T) if l != t and real[b, l, c]]
        return out + [term(anchor, key[o, l, c]) for o in range(B) for l in range(T) if o != b and real[o, l, c]]

    def f_side(b, t, c):
        """The terms of the f side: the h families of h_{t+1+j} with the anchor f_t (matched), or the families
        forecasts and rows (forecasts-rows)."""
        if matched:
            return h_side(f[b, t, c], b, t + 1 + j, c)
        out = [term(f[b, t, c], f[b, t + 1, d]) for d in range(C) if real_f[b, t + 1, d]]
        return out + [term(f[b, t, c], key[o, t + 1 + j, c]) for o in range(B) if o != b and real[o, t + 1 + j, c]]

    anchors_h = [(b, t, c) for b, t, c in itertools.product(range(B), range(T - 1 - j), range(C))
                 if real[b, t, c] and real[b, t + 1 + j, c]]
    anchors_f = [a for a in anchors_h if real_f[a]]
    s_f = {(b, t, c): dot(f[b, t, c], key[b, t + 1 + j, c]) for b, t, c in anchors_f}
    s_r = {(b, t, c): dot(h[b, t, c], key[b, t, c]) for b, t, c in anchors_h}
    pooled = {}   # (t, c): [N_f, N_h, K_f, K_h]
    for b, t, c in anchors_h:
        sides = f_side(b, t, c) if (b, t, c) in s_f else [], h_side(h[b, t, c], b, t, c)
        new = [sum(sides[0]), sum(sides[1]), len(sides[0]), len(sides[1])]
        pooled[t, c] = [a + n for a, n in zip(pooled.get((t, c), [0.0, 0.0, 0, 0]), new)]
    out = {name: [] for name in ("loss", "gap", *PARTS.values())}
    out["s_f"], out["s_r"] = list(s_f.values()), list(s_r.values())
    for b, t, c in anchors_h if rep_pair else anchors_f:
        n_f, n_h, k_f, k_h = pooled[t, c]
        n, k = n_f + n_h, k_f + k_h
        pairs = ([s_f[b, t, c]] if (b, t, c) in s_f else []) + ([s_r[b, t, c]] if rep_pair else [])
        P, num = len(pairs), sum(math.exp(s / TAU) for s in pairs)
        part = math.log(num + n) - math.log(P * math.exp(1 / TAU))      # l_floor + gap_negatives
        values = {"loss": math.log(num + n) - math.log(num), "floor": math.log1p(k * math.exp(-1 / TAU) / P),
                  "negatives": math.log(num + n) - math.log(P * math.exp(1 / TAU) + k),
                  "gap": math.log(P * math.exp(1 / TAU)) - math.log(num), "k_f": k_f, "k_h": k_h,
                  "negatives_f": n_f / n * part, "negatives_h": n_h / n * part}
        for name, v in values.items():
            out[name].append(v)
    return {name: torch.tensor(values, dtype=torch.float64) for name, values in out.items()}


def mean(values):
    return values.mean().float()


def dot(a, b):
    """The dot product of 2 lists of floats, in float64."""
    return sum(x * y for x, y in zip(a, b))


class Grid:
    """The values of a tensor [B, T, C, ...] as Python numbers: grid[b, t, c] is the list of floats of x[b, t, c] (or
    its bool). The loop reads them with no torch operation, and the products and sums run in float64."""

    def __init__(self, x):
        self.values = x.tolist()

    def __getitem__(self, index):
        b, t, c = index
        return self.values[b][t][c]


@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("rep_pair", [True, False])
@pytest.mark.parametrize("layout", ["rollout", "query tokens", "covariate row"])
def test_the_fraction_and_its_parts_against_a_loop_over_the_anchors(layout, rep_pair, matched):
    # rollout: our forecaster, with the depths 0 and 1. query tokens: one depth, and anchors with no forecast. covariate
    # row: also a row with no forecast. The batch has left padding: thus the 2 sides of an anchor have different counts
    # at the window edge.
    f, h, teacher, f1, pad, no_forecast = batch(covariate=layout == "covariate row")
    rollout, no_forecast = ([f1], None) if layout == "rollout" else ([], no_forecast)
    losses, parts = L.contrastive_losses(f, h, teacher, rollout, pad, TAU, L.NEGATIVES, no_forecast, rep_pair,
                                         return_floor=True, matched=matched)
    refs = [loop(f_j, h, teacher, pad, rep_pair, j, no_forecast, matched) for j, f_j in enumerate([f] + rollout)]
    for j, expected in enumerate(refs):
        torch.testing.assert_close(losses[j], mean(expected["loss"]))
    ref = refs[0]
    parts.update(L.positive_parts(f, h, teacher, pad, TAU, no_forecast, rep_pair))
    for name, ref_name in PARTS.items():   # cos_latent also with no representation pair
        torch.testing.assert_close(parts[name], mean(ref[ref_name]))
    torch.testing.assert_close(parts["gap_forecast"] + parts["gap_latent"], mean(ref["gap"]))
    if not rep_pair:   # the numerator is e^(s_f / tau): no gap of the representation pair
        assert float(parts["gap_latent"]) == 0.0
    total = parts["l_floor"] + parts["gap_forecast"] + parts["gap_latent"] + parts["gap_negatives"]
    torch.testing.assert_close(total, losses[0])
    torch.testing.assert_close(parts["negatives_f"] + parts["negatives_h"], parts["l_floor"] + parts["gap_negatives"])


@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("rep_pair", [True, False])
def test_an_anchor_with_no_forecast_gives_a_gradient_to_its_h_only(rep_pair, matched):
    # Row 1 has no forecast. Its h_t gets a gradient: from its representation pair, and in the 2 modes from its h
    # negatives in the pooled negatives of its time. Its forecasts get no gradient, and each gradient is finite.
    f, h, teacher, _, pad, no_forecast = batch(covariate=True)
    f, h = f.requires_grad_(True), h.requires_grad_(True)
    loss = L.contrastive_losses(f, h, teacher, [], pad, TAU, L.NEGATIVES, no_forecast, rep_pair, matched=matched)[0]
    g_f, g_h = torch.autograd.grad(loss, [f, h])
    assert not g_f[1].any() and g_f[0].abs().sum() > 0 and g_h[1].abs().sum() > 0
    assert bool(g_f.isfinite().all()) and bool(g_h.isfinite().all())


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("negatives", [L.NEGATIVES, ("times", "rows")])
def test_the_count_of_the_negatives_is_that_of_zero_vectors(negatives, matched, covariate):
    # k_count.py: with all vectors 0, each term of a family is e^0 = 1, thus the log sum exp of the kept families of a
    # side of an anchor is the log of the count of its negatives. The fraction of an anchor is then log(P + K) - log(P).
    _, _, _, _, pad, no_forecast = batch(covariate=covariate)
    zero, pad_f = torch.zeros(*pad.shape, 4), pad | no_forecast
    sides = (L.f_negatives(zero, zero[:, :-1], zero, pad, pad_f, TAU, negatives, matched=matched),
             L.h_negatives(zero[:, :-1], zero, pad, TAU, negatives, key_first=True))
    counts = L.negative_counts(pad, pad_f, negatives, matched)
    for side, count in zip(sides, counts):
        assert torch.equal(count, torch.logsumexp(torch.stack(side), dim=0).exp().round().long())
    keep_h = ~(pad[:, :-1] | pad[:, 1:])
    keep_f = keep_h & ~no_forecast[:, :-1]
    pooled = [(c * k).sum(0, keepdim=True).expand_as(k).double() for c, k in zip(counts, (keep_f, keep_h))]
    K = pooled[0] + pooled[1]
    for rep_pair in (True, False):
        keep, P = (keep_h, keep_f + 1.0) if rep_pair else (keep_f, 1.0)   # each anchor of the mean, with its P
        losses, parts = L.contrastive_losses(zero, zero, zero, [], pad, TAU, negatives, no_forecast, rep_pair,
                                             return_floor=True, matched=matched)
        torch.testing.assert_close(losses[0], mean(torch.log1p(K / P)[keep]))
        torch.testing.assert_close(parts["l_floor"], mean(torch.log1p(K * math.exp(-1 / TAU) / P)[keep]))
        torch.testing.assert_close(parts["k_f"], mean(pooled[0][keep]))
        torch.testing.assert_close(parts["k_h"], mean(pooled[1][keep]))


def test_the_2_sides_of_a_batch_with_no_padding():
    # A direct count. Each anchor of the h side: C - 1 channels, T - 1 times and (B - 1) T times of the other rows, and
    # each of the B rows of the pool adds its count. matched: f_t has the negatives of h_{t+1}, thus K_f = K_h.
    # forecasts-rows: f_t has the C next forecasts and the B - 1 other rows. An anchor with no forecast is an anchor h_t
    # only: each of the 2 takes its count out of K_f of the B anchors of its time and channel.
    f, h, teacher, _, pad, no_forecast = batch()
    B, T, C = pad.shape
    pad = torch.zeros_like(pad)

    def sides(matched, no_forecast=None):
        parts = L.contrastive_losses(f, h, teacher, [], pad, TAU, L.NEGATIVES, no_forecast, return_floor=True,
                                     matched=matched)[1]
        return [float(parts["k_f"]), float(parts["k_h"])]
    assert sides(True) == [B * (C - 1 + T - 1 + (B - 1) * T)] * 2
    assert sides(False) == [B * (C + B - 1), B * (C - 1 + T - 1 + (B - 1) * T)]
    n = C - 1 + T - 1 + (B - 1) * T
    assert sides(True, no_forecast) == [B * n - 2 * B * n / (B * (T - 1) * C), B * n]


def test_the_forecast_negatives_need_the_contrastive_loss(capsys):
    base = ["--arch", "timestral", "--query-tokens", "--loss", "contrastive"]
    assert train.parse_args(base).forecast_negatives == "forecasts-rows"
    for flags in (base, ["--loss", "contrastive"]):   # the query tokens and our forecaster
        assert train.parse_args(flags + ["--forecast-negatives", "matched"]).forecast_negatives == "matched"
    assert train.parse_args(base + ["--forecast-negatives", "matched", "--negatives", "times,series"]).negatives == (
        "times", "series")
    refused = {"--forecast-negatives needs --loss contrastive": (["--loss", "align"], ["--loss", "values"]),
               "--forecast-negatives matched has no forecasts and no rows family": (
                   base + ["--negatives", "times,rows"], base + ["--negatives", "forecasts"])}
    for message, cases in refused.items():
        for flags in cases:
            with pytest.raises(SystemExit):
                train.parse_args(flags + ["--forecast-negatives", "matched"])
            assert message in capsys.readouterr().err
