"""The fits of the score plots, one for each loss, and the text that explains them.
Fit groups: the runs of each loss, except its 18.0M column (old settings: no good model of that size). The 18.0M
runs of a loss are no target, but each fit of the loss stays at or below them.
Two fits for each loss, both of the form of Chinchilla: the law of each plot, E + K / x^s fitted on that plot alone
(plot_law), and one law L(N, D) for the loss (joint_laws). L_align: the law of the size plot and the compute plot; the
samples plot gives it no input and shows it along the compute-optimal line C = 6 N D. Each fit stays at or below every
point of the plots that it fits, the 18.0M runs of the loss too."""
import numpy as np
from scipy.optimize import linprog

import scaling_law

OUT_OF_FIT = 1.8e7  # the size column that is no target of the fits of each loss: 18.0M
BIN = scaling_law.BIN
GROUPS = {  # loss: (name, color of the runs, color of the fits)
    'align': ('L_align', '#5b9ae6', '#0f4a96'),
    'contrastive': ('contrastive loss', '#f58b55', '#a33a0b'),
}
LEFT_OUT = {'align': '#c4c4c4', 'contrastive': '#e9c9b5'}  # the 18.0M runs of each loss
GROUP_TEXT = {'align': 'the L_align runs, except the 18.0M column (old settings). The fit also stays at or below the '
                       '18.0M L_align runs, with no target there',
              'contrastive': 'the contrastive runs, except the 18.0M column (old settings). The fit also stays at or '
                             'below the 18.0M contrastive runs, with no target there'}
PLOT_RULE = ('a law E + K / x^s fitted on this plot alone (the form of Chinchilla, with one variable). It stays at '
             'or below every stop of the loss. Its largest relative gap to the record stops is the smallest (a linear '
             'program for each s). E, K and s are 0 or more: the score can only go down. A record stop (x) is the '
             'lowest stop of a bin of 0.2 decades that is lower than all the bins on its left: a law that can only '
             'go down cannot follow a higher bin. The data does not fix E: among the fits with a largest gap at most '
             '0.2 points above the best, the one with the largest E.')
X_UNITS = {'D': (1e6, 'D in millions'), 'C': (1e14, 'C in 10^14'), 'C values': (1e18, 'C in 10^18')}
EXPONENTS = np.geomspace(0.005, 3, 80)  # the values of s of the first scan
LAW_RULE = ('one law L(N, D) = E + A / N^alpha + B / D^beta, fitted on the size plot and the compute plot (D = '
            'samples). The samples plot gives no input: no large model has a long run yet. Along the compute-optimal '
            'line (at each C = 6 N D, the N with the lowest law), the law has one curve in each plot, all with one '
            "plateau E: size E + A' / N^alpha, compute E + K / C^gamma, samples E + B' / D^beta. For each E, each of "
            'the 2 curves stays at or below every point of its plot, with the smallest largest relative gap to the '
            'record stops of its plot. A size column counts with a weight: the samples of its longest run over the '
            'most samples of all the runs of the loss. The fit: the E whose larger gap of the 2 plots is the '
            'smallest. The data does not fix E: among the E with a gap at most 0.2 points above the best, the '
            'largest E. Then beta = alpha gamma / (alpha - gamma).')
ONE_SIZE_RULE = ('one law L(D) = E + B / D^beta for a loss with one model size: A / N^alpha is part of E. It stays at '
                 'or below every stop of the loss. Its largest relative gap to the record stops of the samples plot '
                 'and of the compute plot is the smallest.')


def group_of(run):
    """The fit group of a run: its loss ('align' or 'contrastive'), or None in the 18.0M column."""
    return None if float(f"{run['parameters']:.2g}") == OUT_OF_FIT else run['kind']


def fit_points(runs, group, x_of_run, metric):
    """(x, y) of the stops that a fit of the loss aims at, and (x, y) of the other stops of the loss (its runs of
    18.0M), which the fit must stay at or below."""
    def points(members):
        if not members:
            return np.array([]), np.array([])
        return (np.concatenate([x_of_run(r) for r in members]).astype(float),
                np.concatenate([r[metric] for r in members]))
    return (points([r for r in runs if group_of(r) == group]),
            points([r for r in runs if r['kind'] == group and group_of(r) != group]))


def plot_law(x, y, floor=(np.array([]), np.array([])), x_name='D'):
    """PLOT_RULE, for the stops (x, y) of one loss in one plot. floor: (x, y) of other stops that the law must stay at
    or below, with no gap target. x_name: a key of X_UNITS. Returns the law, with its record stops."""
    unit = X_UNITS[x_name][0]
    target = scaling_law.record_lows(np.floor(np.log10(x) / BIN), y)
    bound = (np.concatenate([x, floor[0]]) / unit, np.concatenate([y, floor[1]]))
    aimed = (x[target] / unit, y[target])
    coarse = exponent_scan(bound, aimed, EXPONENTS)
    finer = scaling_law.careful(coarse)[0][3] * np.geomspace(0.85, 1.18, 9)
    (t, e, k, s), close = scaling_law.careful(np.vstack([coarse, exponent_scan(bound, aimed, finer)]))
    return {'E': e, 'K': k, 's': s, 'x_name': x_name, 'largest_gap': t, 'records': (x[target], y[target]),
            'E_range': (close[:, 1].min(), close[:, 1].max())}


def exponent_scan(bound, aimed, exponents):
    """The fit for each exponent s, as rows (largest gap t, E, K, s)."""
    return np.array([(*fit, s) for s in exponents if (fit := one_exponent(bound, aimed, s)) is not None])


def one_exponent(bound, aimed, s):
    """The linear program for one s, in E, K and t: E + K u^-s is at or below each stop (u, y) of bound, and at least
    y - t y at each record of aimed. Returns (t, E, K), or None."""
    (bu, by), (tu, ty) = bound, aimed
    below = np.column_stack([np.ones_like(bu), bu ** -s, np.zeros_like(bu)])
    near = np.column_stack([np.ones_like(tu), tu ** -s, ty])
    result = linprog([0, 0, 1], A_ub=np.vstack([below, -near]), b_ub=np.concatenate([by, -ty]),
                     bounds=[(0, None)] * 3, method='highs')
    return (result.x[2], *result.x[:2]) if result.status == 0 else None


def plot_law_value(law, x):
    """The law of a plot at x (samples, or compute)."""
    return law['E'] + law['K'] * (x / X_UNITS[law['x_name']][0]) ** -law['s']


def plot_law_text(law, unit=True):
    """For example '0.736 + 0.054 / C^0.366 (C in 10^14)'."""
    text = f"{law['E']:.3f} + {law['K']:.3g} / {law['x_name'].split(' ')[0]}^{law['s']:.3g}"
    return text + (f" ({X_UNITS[law['x_name']][1]})" if unit else '')


def laws_title(laws):
    """The law of each loss in one plot, for a title."""
    names = {group: name.split(',')[0] for group, (name, _, _) in GROUPS.items()}
    unit = X_UNITS[next(iter(laws.values()))['x_name']][1]
    return ', '.join(f'{names[g]} {plot_law_text(law, unit=False)}' for g, law in laws.items()) + f' ({unit})'


_LAWS = {}


def joint_laws(runs, metric):
    """The law of each loss for one score (scaling_law.py), fitted once for a set of runs."""
    key = (metric, tuple(sorted(r['name'] for r in runs)))
    if key not in _LAWS:
        _LAWS[key] = {group: scaling_law.fit_law(*law_inputs(runs, group, metric),
                                                 floor=law_inputs(runs, group, metric, aimed=False))
                      for group in GROUPS}
    return _LAWS[key]


def law_inputs(runs, group, metric, aimed=True):
    """N, D and the score of each stop of the runs that the law of a loss aims at, or (aimed False) of the other
    runs of the loss, which the law must stay at or below."""
    members = [r for r in runs if (group_of(r) == group) == aimed and r['kind'] == group]
    if not members:
        return np.array([]), np.array([]), np.array([])
    n = np.concatenate([np.full(len(r['samples']), r['parameters']) for r in members]).astype(float)
    d = np.concatenate([r['samples'] for r in members]).astype(float)
    return n, d, np.concatenate([r[metric] for r in members])


def plot_law_hover(group, metric_name, law):
    """The hover text of the law of a plot."""
    low, high = law['E_range']
    return (f"<b>Law of this plot, {GROUPS[group][0]}</b>: {metric_name} = {plot_law_text(law)}<br>"
            f"Data: {GROUP_TEXT[group]}.<br>Largest gap {law['largest_gap'] * 100:.1f} %. E from {low:.3f} to "
            f"{high:.3f} fits about as well (gap at most 0.2 points more).<br>Rule: " + wrap(PLOT_RULE))


LAW_VIEWS = {'samples': 'Here: the law along the compute-optimal line C = 6 N D, against D, for the models from '
                        '{n0} to 4 times {n}. This plot gives no input to the fit.',
             'size': 'Here: the law along the compute-optimal line, against N, minus E of L_align.',
             'compute': 'Here: the lowest value of the law at each C = 6 N D.'}
ONE_SIZE_VIEWS = {'samples': 'Here: the law at its one size ({n}).',
                  'size': 'Here: the law at the most samples of the loss ({d} samples), minus E of L_align.',
                  'compute': 'Here: the law at its one size, on the line 6 N D = C.'}


def law_hover(group, metric_name, law, view):
    """The hover text of the law of a loss in one plot."""
    n0, n = (f'{v / 1e6:.1f}M' for v in law['n_range'])
    where = (ONE_SIZE_VIEWS if law['one_size'] else LAW_VIEWS)[view].format(n=n, n0=n0,
                                                                           d=f"{law['d_range'][1] / 1e6:.1f}M")
    near = law['near_best']
    spread = f"E from {near['E'][0]:.3f} to {near['E'][1]:.3f}"
    head = f"<b>Joint law of {GROUPS[group][0]}</b>: {metric_name} = {scaling_law.law_text(law)}"
    if law['one_size']:
        note = '<br>' + wrap(law['note']) if 'note' in law else ''
        return (f"{head} (D in millions)<br>{where}{note}<br>Largest gap {law['largest_gap'] * 100:.1f} %. These fit "
                f"about as well (gap at most 0.2 points more): {spread}.<br>Rule: " + wrap(ONE_SIZE_RULE))
    spread += f", alpha / beta from {near['alpha_over_beta'][0]:.2f} to {near['alpha_over_beta'][1]:.2f}"
    gaps = law['gaps']
    return (f"{head} (N, D in millions)<br>Curves: {scaling_law.curves_text(law)} (C = 6 N D in 10^12)<br>{where}"
            f"<br>Largest gap: size plot {gaps['size'] * 100:.1f} %, compute plot {gaps['compute'] * 100:.1f} %. "
            f"a = gamma / alpha = {law['gamma'] / law['alpha']:.2f}: the compute-optimal N ~ C^a. These fit about as "
            f"well (gap at most 0.2 points more): {spread}.<br>Rule: " + wrap(LAW_RULE))


def law_notes(runs):
    """The note of each law with one (law of the largest column of a loss that has several sizes), as one text."""
    notes = {f"{GROUPS[group][0]}: {law['note']}" for metric in ('gm_mase', 'gm_crps')
             for group, law in joint_laws(runs, metric).items() if 'note' in law}
    return ' '.join(sorted(notes))


def wrap(text, width=90):
    """Line breaks for a hover label."""
    lines, line = [], ''
    for word in text.split():
        if len(line) + len(word) > width:
            lines.append(line)
            line = ''
        line += word + ' '
    return '<br>'.join(lines + [line.strip()])


SIZE_RULE = ('the line in log-log space at or below each column minimum, with a slope of 0 or less, whose largest '
             'weighted gap to a column minimum is the smallest (a linear program). Weight of a column: the samples of '
             'its longest run over the most samples of all the columns. The y axis is the score minus E, the plateau '
             'of the joint law of L_align: the data does not fix E. The line fits the L_align runs only.')


def size_fit_text(metric_name, slope, weights):
    """The hover text of the size line. weights: the weight of each column, as text."""
    return (f'<b>Line of this plot, {GROUPS["align"][0]}</b>: {metric_name} - E ~ N^{slope:+.4f}<br>'
            f'Data: the lowest stop of each size column of L_align (the 18.0M column stays out).<br>Weights: '
            f'{weights}.<br>Rule: ' + wrap(SIZE_RULE))
