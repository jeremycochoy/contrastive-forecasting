"""The fits of the score plots, one for each loss, and the text that explains them.
Fit groups: L_align, the runs below 15M parameters (its 18.0M runs are no target: no good model of that size);
contrastive loss, its runs, which all have 18.0M parameters.
Two fits for each loss: the line of each plot (envelope_fit), and one law for the 3 plots (joint_laws). Both stay at
or below every stop of the loss, the 18.0M L_align runs too: no fit crosses a stop of its loss."""
import numpy as np
from scipy.optimize import linprog

import scaling_law

FIT_LIMIT = 1.5e7  # the 18.0M column is no target of the L_align fits
BIN = scaling_law.BIN
GROUPS = {  # loss: (name, color of the runs, color of the fits)
    'align': ('L_align, below 15M', '#5b9ae6', '#0f4a96'),
    'contrastive': ('contrastive loss, 18.0M', '#f58b55', '#a33a0b'),
}
LEFT_OUT = '#c4c4c4'  # the L_align runs of 18.0M
GROUP_TEXT = {'align': 'the L_align runs below 15M parameters. The fit also stays at or below the 18.0M L_align '
                       'runs, with no target there',
              'contrastive': 'the 16 contrastive runs, which all have 18.0M parameters'}
LINE_RULE = ('the line in log-log space at or below every stop of the loss, with a slope of 0 or less, whose largest '
             'gap to the record stops is the smallest (a linear program). A record stop (x) is the lowest stop of a '
             'bin of 0.2 decades that is lower than all the bins on its left. A line that can only go down cannot '
             'follow a bin that is higher than a bin on its left: such a bin has no run that trained well there.')
LAW_RULE = ('one law L(N, D) = E + A / N^alpha + B / D^beta for the 3 plots: samples, size and compute (D = samples). '
            'It stays at or below every stop of the loss. Its largest relative gap to the record stops of the 3 '
            'plots is the smallest. In each plot, the law shows its lowest value over the other variable, within the '
            'runs of the loss. A size column counts with a weight: the samples of its longest run over the most '
            'samples of all the runs of the loss.')


def group_of(run):
    """The fit group of a run: 'align' (below 18.0M), 'contrastive', or None (L_align at 18.0M)."""
    if run['kind'] == 'contrastive':
        return 'contrastive'
    return 'align' if float(f"{run['parameters']:.2g}") < FIT_LIMIT else None


def fit_points(runs, group, x_of_run, metric):
    """(x, y) of the stops that a fit of the loss aims at, and (x, y) of the other stops of the loss (the L_align
    runs of 18.0M), which the fit must stay at or below."""
    def points(members):
        if not members:
            return np.array([]), np.array([])
        return (np.concatenate([x_of_run(r) for r in members]).astype(float),
                np.concatenate([r[metric] for r in members]))
    return (points([r for r in runs if group_of(r) == group]),
            points([r for r in runs if r['kind'] == group and group_of(r) != group]))


def envelope_fit(x, y, floor=(np.array([]), np.array([]))):
    """LINE_RULE. floor: (x, y) of other stops that the line must stay at or below, with no gap target.
    Returns (slope, intercept, the record stops) of log y = intercept + slope log x."""
    lx, ly = np.log(x), np.log(y)
    target = scaling_law.record_lows(np.floor(np.log10(x) / BIN), y)
    bx, by = np.log(np.concatenate([x, floor[0]])), np.log(np.concatenate([y, floor[1]]))
    below = np.column_stack([np.ones_like(bx), bx, np.zeros_like(bx)])
    near = -np.column_stack([np.ones(len(target)), lx[target], np.ones(len(target))])
    result = linprog([0, 0, 1], A_ub=np.vstack([below, near]), b_ub=np.concatenate([by, -ly[target]]),
                     bounds=[(None, None), (None, 0), (0, None)], method='highs')
    intercept, slope, _ = result.x
    return slope, intercept, (x[target], y[target])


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


def fit_text(group, metric_name, x_name, slope):
    """The hover text of the line of a plot."""
    return (f'<b>Line of this plot, {GROUPS[group][0]}</b>: {metric_name} ~ {x_name}^{slope:+.4f}<br>'
            f'Data: {GROUP_TEXT[group]}.<br>Rule: ' + wrap(LINE_RULE))


LAW_VIEWS = {'samples': 'Here: the law at the largest N of the loss ({n}).',
             'size': 'Here: the law at the most samples of the loss ({d} samples), minus E of L_align.',
             'compute': 'Here: the lowest value of the law on the line 6 N D = C, for N from {n0} to {n}.'}


def law_hover(group, metric_name, law, view):
    """The hover text of the law of a loss in one plot."""
    n0, n = (f'{v / 1e6:.1f}M' for v in law['n_range'])
    where = LAW_VIEWS[view].format(n=n, n0=n0, d=f"{law['d_range'][1] / 1e6:.1f}M")
    near = law['near_best']
    spread = f"E from {near['E'][0]:.3f} to {near['E'][1]:.3f}"
    if not law['one_size']:
        spread += f", alpha / beta from {near['alpha_over_beta'][0]:.2f} to {near['alpha_over_beta'][1]:.2f}"
    size_note = '<br>One size only: A / N^alpha is part of E.' if law['one_size'] else ''
    return (f"<b>Joint law of {GROUPS[group][0]}</b>: {metric_name} = {scaling_law.law_text(law)} "
            f"(N, D in millions)<br>{where}{size_note}<br>Largest gap {law['largest_gap'] * 100:.1f} %. These fit about "
            f"as well (gap at most 0.2 points more): {spread}.<br>Rule: " + wrap(LAW_RULE))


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
             'of the joint law of L_align: the data does not fix E. The contrastive runs have one size (18.0M): no '
             'line against the size.')


def size_fit_text(metric_name, slope, weights):
    """The hover text of the size line. weights: the weight of each column, as text."""
    return (f'<b>Line of this plot, {GROUPS["align"][0]}</b>: {metric_name} - E ~ N^{slope:+.4f}<br>'
            f'Data: the lowest stop of each size column of L_align (the 18.0M column stays out).<br>Weights: '
            f'{weights}.<br>Rule: ' + wrap(SIZE_RULE))
