"""The fits of the score plots, one for each loss, and the text that explains them.
Fit groups: L_align, the runs of 6.5M to 11.6M parameters (its 18.0M runs stay out: no good model of that size);
contrastive loss, its runs, which all have 18.0M parameters.
Two fits for each loss: the line of each plot (envelope_fit), and one law for the 3 plots (joint_laws)."""
import numpy as np
from scipy.optimize import linprog

import scaling_law

FIT_LIMIT = 1.5e7  # the 18.0M column stays out of the L_align fits
BIN = scaling_law.BIN
GROUPS = {  # loss: (name, color of the runs, color of the fits)
    'align': ('L_align, 6.5M to 11.6M', '#5b9ae6', '#0f4a96'),
    'contrastive': ('contrastive loss, 18.0M', '#f58b55', '#a33a0b'),
}
LEFT_OUT = '#c4c4c4'  # the L_align runs of 18.0M
GROUP_TEXT = {'align': 'the L_align runs of 6.5M to 11.6M parameters (the 18.0M L_align runs stay out)',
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


def envelope_fit(x, y):
    """LINE_RULE. Returns (slope, intercept, the record stops) of log y = intercept + slope log x."""
    lx, ly = np.log(x), np.log(y)
    target = scaling_law.record_lows(np.floor(np.log10(x) / BIN), y)
    below = np.column_stack([np.ones_like(lx), lx, np.zeros_like(lx)])
    near = -np.column_stack([np.ones(len(target)), lx[target], np.ones(len(target))])
    result = linprog([0, 0, 1], A_ub=np.vstack([below, near]), b_ub=np.concatenate([ly, -ly[target]]),
                     bounds=[(None, None), (None, 0), (0, None)], method='highs')
    intercept, slope, _ = result.x
    return slope, intercept, (x[target], y[target])


_LAWS = {}


def joint_laws(runs, metric):
    """The law of each loss for one score (scaling_law.py), fitted once for a set of runs."""
    key = (metric, tuple(sorted(r['name'] for r in runs)))
    if key not in _LAWS:
        _LAWS[key] = {group: scaling_law.fit_law(*law_inputs(runs, group, metric)) for group in GROUPS}
    return _LAWS[key]


def law_inputs(runs, group, metric):
    """N, D and the score of each stop of the runs of a loss."""
    members = [r for r in runs if group_of(r) == group]
    n = np.concatenate([np.full(len(r['samples']), r['parameters']) for r in members])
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
             'its longest run over the most samples of all the columns (11.6M: 0.2, its runs saw at most 5.1M '
             'samples). The y axis is the score minus E, the plateau of the joint law of L_align: the data does not '
             'fix E. The contrastive runs have one size (18.0M): no line against the size.')


def size_fit_text(metric_name, slope):
    return (f'<b>Line of this plot, L_align, 6.5M to 11.6M</b>: {metric_name} - E ~ N^{slope:+.4f}<br>'
            f'Data: the lowest stop of each size column of L_align (the 18.0M column stays out).<br>Rule: '
            + wrap(SIZE_RULE))
