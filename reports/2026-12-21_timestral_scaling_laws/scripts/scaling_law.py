"""The law L(N, D) = E + A / N^alpha + B / D^beta of Chinchilla, fitted for one loss as the envelope of its stops in
the 3 plots together: the score against the samples D, against the model size N, and against the compute C = 6 N D.
In each plot, the law has one curve: its lowest value over the other variable, within the fitted runs.
  samples: the law at the largest N of the runs.
  size: the law at the largest D of the runs.
  compute: the lowest value of the law on the line 6 N D = C, for N from the smallest to the largest N of the runs.
The rule: the law stays at or below every stop, so each curve stays at or below every point of its plot. E, A and B
are 0 or more: the score can only go down with N and with D. The largest relative gap between a curve and the
record stops of its plot is the smallest. A record stop is the lowest stop of a bin that is lower than all the bins
on its left: a law that can only go down cannot follow a higher bin. Bins: 0.2 decades of D, one bin for each model
size, 0.2 decades of C. A size column counts with a weight: the samples of its longest run over the most samples of
all the runs.
For each (alpha, beta) of a grid, this is a linear program in E, A, B and the largest gap t. The data does not fix E:
among the fits with a largest gap at most 0.2 points above the best, the law with the largest E (the most careful).
One model size only (the contrastive runs): A / N^alpha is a constant, part of E."""
import numpy as np
from scipy.optimize import linprog

GRID = np.geomspace(0.02, 2.5, 40)
BIN = 0.2  # decades of D and of C in a bin
LINE_POINTS = 24  # points of the line 6 N D = C in the fit
NEAR_BEST = 0.002  # the fits with a largest gap at most this much above the best one fit about as well


def size_key(n):
    """The model size of a stop, rounded to 2 digits: one column of the size plot."""
    return np.array([float(f'{v:.2g}') for v in n])


def record_lows(keys, y):
    """The index of the lowest stop of each bin, for the bins lower than all the bins on their left (keys grow with
    x). A law that can only go down cannot follow a bin that is higher than a bin on its left."""
    lows = [np.flatnonzero(keys == k)[np.argmin(y[keys == k])] for k in np.unique(keys)]
    return np.array([i for j, i in enumerate(lows) if all(y[i] < y[earlier] for earlier in lows[:j])])


def stop_set(n, d, y, floor=None):
    """The stops of one loss in millions (N, D), the record stops of the 3 plots, and the weight of each size
    record: the samples of the longest run of its column over the most samples of all the runs. floor: (N, D, score)
    of other stops of the loss, which the law must stay at or below with no gap target; 'bound' holds all of them."""
    bound = (n, d, y) if floor is None else tuple(np.concatenate([a, b]) for a, b in zip((n, d, y), floor))
    n, d = n / 1e6, d / 1e6
    c, columns = 6 * n * d, size_key(n)
    size = record_lows(columns, y)
    return {'n': n, 'd': d, 'y': y, 'c': c, 'one_size': len(np.unique(columns)) == 1,
            'bound': (bound[0] / 1e6, bound[1] / 1e6, bound[2]),
            'samples': record_lows(np.floor(np.log10(d) / BIN), y), 'size': size,
            'size_weight': np.array([d[columns == columns[i]].max() for i in size]) / d.max(),
            'compute': record_lows(np.floor(np.log10(c) / BIN), y)}


def near_rows(stops, alpha, beta):
    """For each record of each plot: (1, N^-alpha, D^-beta, score of the record / weight) at the point of the curve.
    The row L >= y - t y / weight keeps the weighted relative gap of the record at most t."""
    n, d, y, c = (stops[k] for k in 'ndyc')
    s, z, k = stops['samples'], stops['size'], stops['compute']
    line = np.geomspace(n.min(), n.max(), LINE_POINTS)
    on_line = np.repeat(c[k], len(line)) / (6 * np.tile(line, len(k)))
    return np.vstack([
        np.column_stack([np.ones(len(s)), np.full(len(s), n.max() ** -alpha), d[s] ** -beta, y[s]]),
        np.column_stack([np.ones(len(z)), n[z] ** -alpha, np.full(len(z), d.max() ** -beta),
                         y[z] / stops['size_weight']]),
        np.column_stack([np.ones(len(on_line)), np.tile(line, len(k)) ** -alpha, on_line ** -beta,
                         np.repeat(y[k], len(line))])])


def fit_terms(stops, alpha, beta):
    """The linear program for one (alpha, beta): variables E, A, B, t. Returns (t, E, A, B), or None."""
    y, (bn, bd, by) = stops['y'], stops['bound']
    below = np.column_stack([np.ones_like(by), bn ** -alpha, bd ** -beta, np.zeros_like(by)])
    near = near_rows(stops, alpha, beta)
    bounds = [(0, None), (0, 0) if stops['one_size'] else (0, None), (0, None), (0, None)]
    targets = np.concatenate([y[stops[view]] for view in ('samples', 'size')]
                             + [np.repeat(y[stops['compute']], LINE_POINTS)])
    result = linprog(c=[0, 0, 0, 1], A_ub=np.vstack([below, -near]), b_ub=np.concatenate([by, -targets]),
                     bounds=bounds, method='highs')
    return (result.x[3], *result.x[:3]) if result.status == 0 else None


def scan(stops, alphas, betas):
    """Every fit of a grid of exponents, as rows (t, E, A, B, alpha, beta)."""
    fits = [(fit, alpha, beta) for alpha in alphas for beta in betas
            if (fit := fit_terms(stops, alpha, beta)) is not None]
    return np.array([(*fit, alpha, beta) for fit, alpha, beta in fits])


def careful(fits):
    """Among the fits with a largest gap at most NEAR_BEST above the best: the one with the largest E. The data does
    not fix E; the largest E gives the most careful law, with the smallest gains from more N and more D."""
    close = fits[fits[:, 0] <= fits[:, 0].min() + NEAR_BEST]
    return close[np.argmax(close[:, 1])], close


def fit_law(n, d, y, floor=None):
    """The envelope law of one loss (N, D in parameters and samples): a coarse grid, then a finer grid around the
    careful fit. 'near_best': the range of E, alpha, beta and alpha / beta over the fits that fit about as well.
    floor: (N, D, score) of other stops of the loss that the law must stay at or below (stop_set)."""
    stops = stop_set(n, d, y, floor)
    alphas = [1.0] if stops['one_size'] else GRID
    coarse = scan(stops, alphas, GRID)
    (_, _, _, _, alpha, beta), _ = careful(coarse)
    finer = lambda x: x * np.geomspace(0.85, 1.18, 9)
    fine = scan(stops, [alpha] if stops['one_size'] else finer(alpha), finer(beta))
    (t, e, a, b, alpha, beta), close = careful(np.vstack([coarse, fine]))
    ranges = {'E': close[:, 1], 'alpha': close[:, 4], 'beta': close[:, 5], 'alpha_over_beta': close[:, 4] / close[:, 5]}
    largest = d[size_key(n) == size_key(n).max()]
    return {'E': e, 'A': a, 'B': b, 'alpha': alpha, 'beta': beta, 'largest_gap': t, 'one_size': stops['one_size'],
            'n_range': (n.min(), n.max()), 'd_range': (d.min(), d.max()),
            'd_range_largest': (largest.min(), largest.max()),
            'near_best': {k: (float(v.min()), float(v.max())) for k, v in ranges.items()}}


def ratio_profile(n, d, y, ratios, floor=None):
    """For each fixed alpha / beta: the fit with the smallest largest gap, as (ratio, gap, E, alpha, beta). Beta stays
    at most 3: a larger beta makes the D term a step at 1M samples."""
    stops, alphas = stop_set(n, d, y, floor), np.geomspace(0.005, 4, 120)
    rows = []
    for ratio in ratios:
        fits = [(fit, a) for a in alphas if a / ratio <= 3 and (fit := fit_terms(stops, a, a / ratio)) is not None]
        (gap, e, _, _), alpha = min(fits, key=lambda f: f[0][0])
        rows.append((ratio, gap, e, alpha, alpha / ratio))
    return rows


def law_value(law, n, d):
    """The law at N parameters and D samples."""
    size_term = 0.0 if law['one_size'] else law['A'] * (n / 1e6) ** -law['alpha']
    return law['E'] + size_term + law['B'] * (d / 1e6) ** -law['beta']


def samples_curve(law, d):
    """The law at the largest N of the runs. Only D within the samples of the runs of that size has data."""
    return law_value(law, law['n_range'][1], d)


def size_curve(law, n):
    return law_value(law, n, law['d_range'][1])


def compute_curve(law, c):
    """The lowest value of the law on the line 6 N D = C, for N in the range of the runs."""
    line = np.geomspace(*law['n_range'], 200)
    return np.min([law_value(law, size, c / (6 * size)) for size in line], axis=0)


def optimal_samples(law, n):
    """D that gives the lowest law value at a fixed compute 6 N D, for a model of N parameters:
    alpha A N^-alpha = beta B D^-beta, so D = (beta B / (alpha A))^(1 / beta) N^(alpha / beta)."""
    a, b, alpha, beta = law['A'], law['B'], law['alpha'], law['beta']
    return 1e6 * (beta * b / (alpha * a)) ** (1 / beta) * (n / 1e6) ** (alpha / beta)


def law_text(law):
    """The law in one line, N and D in millions."""
    size_term = '' if law['one_size'] else f" + {law['A']:.3g} / N^{law['alpha']:.3g}"
    return f"{law['E']:.3f}{size_term} + {law['B']:.3g} / D^{law['beta']:.3g}"
