"""The law L(N, D) = E + A / N^alpha + B / D^beta of Chinchilla, one law for each loss.

Several model sizes (L_align): the law of the 2 plots that the data supports, the size plot and the compute plot
(C = 6 N D, D in samples). The samples plot gives no input: no large model has a long run yet. Along the
compute-optimal line (at each C, the N with the lowest law), the law has one curve in each plot, all with one plateau E:
  size: E + A' / N^alpha, compute: E + K / C^gamma, samples: E + B' / D^beta, with gamma = alpha beta / (alpha + beta).
For each E of a grid, the size curve and the compute curve: each stays at or below every point of its plot (the
lowest stop of each size column, each stop), and has the smallest largest relative gap to the record stops of its plot.
A size column counts with a weight: the samples of its longest run over the most samples of all the runs. The fit: the
E whose larger gap of the 2 plots is the smallest. The data does not fix E: among the E with a gap at most 0.2 points
above the best, the largest E (the most careful). Then beta = alpha gamma / (alpha - gamma), and A and B follow.

One model size only (the contrastive runs): the law stays at or below every stop, and its largest relative gap to the
record stops of the samples plot and of the compute plot is the smallest. A / N^alpha is a constant, part of E.
For each beta of a grid, this is a linear program in E, B and the largest gap t.
A record stop is the lowest stop of a bin that is lower than all the bins on its left: a law that can only go down
cannot follow a higher bin. Bins: 0.2 decades of D, one bin for each model size, 0.2 decades of C."""
import numpy as np
from scipy.optimize import linprog

GRID = np.geomspace(0.02, 2.5, 40)
BIN = 0.2  # decades of D and of C in a bin
LINE_POINTS = 24  # points of the line 6 N D = C in the fit
NEAR_BEST = 0.002  # the fits with a largest gap at most this much above the best one fit about as well
EXPONENTS = np.geomspace(0.005, 3, 600)  # alpha of the size curve and gamma of the compute curve
PLATEAUS = 400  # the values of E of the first scan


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
    """The law of one loss (N, D in parameters and samples). floor: (N, D, score) of other stops of the loss that the
    law must stay at or below, with no gap target."""
    columns = size_key(n)
    if len(np.unique(columns)) == 1:
        return fit_envelope_law(n, d, y, floor)
    law = fit_two_plot_law(n, d, y, floor)
    return law if law is not None else largest_column_law(n, d, y, floor)


def largest_column_law(n, d, y, floor=None):
    """When no E gives gamma < alpha: the law of the size column with the most stops, with the other stops as
    floor, and a note."""
    columns = size_key(n)
    column = max(np.unique(columns), key=lambda c: (np.sum(columns == c), c))
    keep = columns == column
    rest = (n[~keep], d[~keep], y[~keep])
    floor = rest if floor is None else tuple(np.concatenate([a, b]) for a, b in zip(rest, floor))
    law = fit_envelope_law(n[keep], d[keep], y[keep], floor)
    law['note'] = (f'No law of the size and compute plots: at each E, the compute plot falls faster than the size '
                   f'plot (a > 1). Thus the law of the {n[keep].mean() / 1e6:.1f}M column, the column with the most stops.')
    return law


def fit_envelope_law(n, d, y, floor=None):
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


def column_lows(n, d, y):
    """The lowest stop of each size column: arrays of N, score, and the samples of the longest run of the column."""
    columns, rows = size_key(n), []
    for key in np.unique(columns):
        inside = columns == key
        low = np.flatnonzero(inside)[np.argmin(y[inside])]
        rows.append((n[low], y[low], d[inside].max()))
    return tuple(np.array(v) for v in zip(*rows))


def two_plot_inputs(n, d, y, floor=None):
    """The points of the size plot and of the compute plot, N and D in millions, C = 6 N D: for each plot,
    (bound, aimed). bound (x, y): the curve stays at or below them. aimed (x, y, weight): the gap targets."""
    fn, fd, fy = (np.array([]),) * 3 if floor is None else floor
    n, d, fn, fd = n / 1e6, d / 1e6, fn / 1e6, fd / 1e6
    columns_n, columns_y, longest = column_lows(n, d, y)
    bound_n, bound_y, _ = column_lows(np.concatenate([n, fn]), np.concatenate([d, fd]), np.concatenate([y, fy]))
    c = 6 * n * d
    records = record_lows(np.floor(np.log10(c) / BIN), y)
    size = ((bound_n, bound_y), (columns_n, columns_y, longest / longest.max()))
    compute = ((np.concatenate([c, 6 * fn * fd]), np.concatenate([y, fy])),
               (c[records], y[records], np.ones(len(records))))
    return size, compute


def best_curve(e, bound, aimed):
    """E fixed: the curve E + K x^-s at or below each point (x, y) of bound, with the smallest largest weighted gap
    w (y - curve) / y at the points (x, y, w) of aimed. For each s, the largest K that bound allows.
    Returns (gap, K, s), or None when a point of bound is at or below E."""
    (bx, by), (ax, ay, aw) = bound, aimed
    if by.min() <= e:
        return None
    s = EXPONENTS[:, None]
    k = np.min((by - e) * bx ** s, axis=1)
    gaps = np.max(aw * (ay - e - k[:, None] * ax ** -s) / ay, axis=1)
    best = int(np.argmin(gaps))
    return gaps[best], k[best], EXPONENTS[best]


def plateau_rows(plateaus, size, compute):
    """For each E: (larger gap, E, size gap, A', alpha, compute gap, K, gamma). Only the E with gamma < alpha: the
    compute-optimal model then grows slower than the compute (N_opt ~ C^(gamma / alpha))."""
    rows = []
    for e in plateaus:
        on_size, on_compute = best_curve(e, *size), best_curve(e, *compute)
        if on_size is not None and on_compute is not None and on_compute[2] < on_size[2]:
            rows.append((max(on_size[0], on_compute[0]), e, *on_size, *on_compute))
    return np.array(rows)


def chinchilla_terms(a_size, alpha, k, gamma):
    """A, B and beta of L(N, D) from the size curve E + A' N^-alpha and the compute curve E + K C^-gamma (N, D in
    millions, C = 6 N D): beta = alpha gamma / (alpha - gamma), A = A' beta / (alpha + beta), and B from the
    compute-optimal model at C = 1: A' N^-alpha = K and alpha A N^-alpha = beta B D^-beta."""
    beta = alpha * gamma / (alpha - gamma)
    a = a_size * beta / (alpha + beta)
    n_opt = (a_size / k) ** (1 / alpha)
    b = alpha * a * n_opt ** -alpha * (1 / (6 * n_opt)) ** beta / beta
    return a, b, beta


def fit_two_plot_law(n, d, y, floor=None):
    """The law of the 2 plots (module docstring): a scan of E, then a finer scan around the careful E. None when no E
    gives gamma < alpha."""
    size, compute = two_plot_inputs(n, d, y, floor)
    top = min(size[0][1].min(), compute[0][1].min())
    coarse = plateau_rows(np.linspace(0.0, top, PLATEAUS, endpoint=False), size, compute)
    if not len(coarse):
        return None
    step = top / PLATEAUS
    e0 = careful(coarse)[0][1]
    rows = np.vstack([coarse, plateau_rows(np.linspace(max(e0 - 2 * step, 0), min(e0 + 2 * step, top), 200,
                                                       endpoint=False), size, compute)])
    (t, e, size_gap, a_size, alpha, compute_gap, k, gamma), close = careful(rows)
    a, b, beta = chinchilla_terms(a_size, alpha, k, gamma)
    betas = close[:, 4] * close[:, 7] / (close[:, 4] - close[:, 7])
    ranges = {'E': close[:, 1], 'alpha': close[:, 4], 'beta': betas, 'alpha_over_beta': close[:, 4] / betas}
    largest = d[size_key(n) == size_key(n).max()]
    return {'E': e, 'A': a, 'B': b, 'alpha': alpha, 'beta': beta, 'gamma': gamma, 'K': k, 'A_size': a_size,
            'B_samples': b * (1 + beta / alpha), 'largest_gap': t, 'gaps': {'size': size_gap, 'compute': compute_gap},
            'fit': 'two plots', 'one_size': False, 'n_range': (n.min(), n.max()), 'd_range': (d.min(), d.max()),
            'd_range_largest': (largest.min(), largest.max()),
            'near_best': {key: (float(v.min()), float(v.max())) for key, v in ranges.items()}}


def plateau_profile(n, d, y, plateaus, floor=None):
    """For each E of plateaus: (E, size gap, compute gap, alpha, gamma, beta, a = gamma / alpha), N_opt ~ C^a."""
    size, compute = two_plot_inputs(n, d, y, floor)
    for t, e, size_gap, _, alpha, compute_gap, _, gamma in plateau_rows(plateaus, size, compute):
        yield e, size_gap, compute_gap, alpha, gamma, alpha * gamma / (alpha - gamma), gamma / alpha


def law_value(law, n, d):
    """The law at N parameters and D samples."""
    size_term = 0.0 * np.asarray(n, float) if law['one_size'] else law['A'] * (n / 1e6) ** -law['alpha']
    return law['E'] + size_term + law['B'] * (d / 1e6) ** -law['beta']


def two_plots(law):
    return law.get('fit') == 'two plots'


def samples_curve(law, d):
    """Two plots: the law along the compute-optimal line, against D. One size: the law at that size."""
    if two_plots(law):
        return law['E'] + law['B_samples'] * (d / 1e6) ** -law['beta']
    return law_value(law, law['n_range'][1], d)


def size_curve(law, n):
    """Two plots: the law along the compute-optimal line, against N. One size: the law at the most samples."""
    if two_plots(law):
        return law['E'] + law['A_size'] * (n / 1e6) ** -law['alpha']
    return law_value(law, n, law['d_range'][1])


def compute_curve(law, c):
    """The lowest value of the law at each C = 6 N D: two plots, E + K / C^gamma (C in 10^12, N and D in millions);
    one size, on the line 6 N D = C, for N in the range of the runs."""
    if two_plots(law):
        return law['E'] + law['K'] * (c / 1e12) ** -law['gamma']
    line = np.geomspace(*law['n_range'], 200)
    return np.min([law_value(law, size, c / (6 * size)) for size in line], axis=0)


def compute_span(law, span):
    """The compute of the curve of the compute plot: span, or for a law of one size, the compute of its own stops (6 N
    D at that size), a little wider."""
    if not law['one_size']:
        return span
    n = law['n_range'][1]
    return np.geomspace(6 * n * law['d_range'][0] / 1.3, 6 * n * law['d_range'][1] * 1.3, len(span))


def samples_span(law, points=60):
    """The samples of the curve of the samples plot. Two plots: the compute-optimal D of the models from the smallest
    run to 4 times the largest run. One size: the samples of the runs of that size, a little wider."""
    if two_plots(law):
        return np.geomspace(optimal_samples(law, law['n_range'][0]), optimal_samples(law, 4 * law['n_range'][1]),
                            points)
    low, high = law['d_range_largest']
    return np.geomspace(low / 1.3, high * 1.3, points)


def optimal_samples(law, n):
    """D that gives the lowest law value at a fixed compute 6 N D, for a model of N parameters:
    alpha A N^-alpha = beta B D^-beta, so D = (beta B / (alpha A))^(1 / beta) N^(alpha / beta)."""
    a, b, alpha, beta = law['A'], law['B'], law['alpha'], law['beta']
    return 1e6 * (beta * b / (alpha * a)) ** (1 / beta) * (n / 1e6) ** (alpha / beta)


def curves_text(law):
    """The 3 curves of a law of 2 plots, N and D in millions, C = 6 N D in 10^12."""
    return (f"size {law['E']:.3f} + {law['A_size']:.3g} / N^{law['alpha']:.3g}, compute {law['E']:.3f} + "
            f"{law['K']:.3g} / C^{law['gamma']:.3g}, samples {law['E']:.3f} + {law['B_samples']:.3g} / "
            f"D^{law['beta']:.3g}")


def law_text(law):
    """The law in one line, N and D in millions."""
    size_term = '' if law['one_size'] else f" + {law['A']:.3g} / N^{law['alpha']:.3g}"
    return f"{law['E']:.3f}{size_term} + {law['B']:.3g} / D^{law['beta']:.3g}"
