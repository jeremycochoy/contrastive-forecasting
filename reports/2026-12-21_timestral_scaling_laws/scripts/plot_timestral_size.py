"""Figure 3: GIFT-Eval GM-MASE and GM-CRPS of each stop against the model size, log-log.
The color gives the samples that the model saw at that stop. The runs of one size are spread
a little sideways, so that the points of each run form a short column."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, NullLocator
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
from envelope import GROUPS, joint_laws
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT, all_scores, load_details

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_size_loglog.png')
SAMPLE_COLORS = LinearSegmentedColormap.from_list('samples', plt.cm.plasma(np.linspace(0.0, 0.9, 256)))
MARKERS = {'align': 'o', 'contrastive': '^'}
NAMES = {'align': 'L_align', 'contrastive': 'contrastive loss'}
FIT_LIMIT = 1.5e7  # the 18.0M column stays out of the envelope fit: no good model of that size
ENVELOPE_RANGE = (5.8e6, 1.3e7)
SPREAD = 0.012  # half width of the sideways spread of the runs of one size, in decades
METRICS = {  # column: (axis label, y limits, y ticks)
    'gm_mase': ('GM-MASE on GIFT-Eval (lower is better)', (0.775, 0.86), [0.78, 0.8, 0.82, 0.84, 0.86]),
    'gm_crps': ('GM-CRPS on GIFT-Eval (lower is better)', (0.54, 0.60), [0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6]),
}


def plateaus(runs):
    """E of the joint law of L_align for each score (envelope.joint_laws). The data does not fix E."""
    return {m: joint_laws(runs, m)['align']['E'] for m in METRICS}


def column_minima(runs, metric, plateau=0.0):
    """The lowest score minus the plateau of each size column below FIT_LIMIT, as (parameters, value, weight).
    Weight: the samples of the longest run of the column over the most samples of all the columns."""
    best, longest = {}, {}
    for run in runs:
        group, j = float(f"{run['parameters']:.2g}"), int(np.argmin(run[metric]))
        if group >= FIT_LIMIT:
            continue
        longest[group] = max(longest.get(group, 0), run['samples'].max())
        if group not in best or run[metric][j] - plateau < best[group][1]:
            best[group] = (run['parameters'], run[metric][j] - plateau)
    most = max(longest.values())
    return sorted((n, value, longest[group] / most) for group, (n, value) in best.items())


def envelope_fit(runs, metric, plateau=0.0):
    """The line in log-log space at or below each column minimum, with a slope of 0 or less (the score can only go
    down with the model size), whose largest weighted gap to a column minimum is the smallest (a linear program).
    Returns (slope, intercept) of log score = intercept + slope log N."""
    n, value, weight = (np.array(v) for v in zip(*column_minima(runs, metric, plateau)))
    x, y = np.log(n), np.log(value)
    # variables: intercept c, slope s, largest weighted gap t. minimize t, with 0 <= w (y - c - s x) <= t, s <= 0
    rows = [[1, xi, 0] for xi in x] + [[-1, -xi, -1 / wi] for xi, wi in zip(x, weight)]
    bounds = [(None, None), (None, 0), (0, None)]
    result = linprog(c=[0, 0, 1], A_ub=rows, b_ub=[*y, *(-y)], bounds=bounds, method='highs')
    intercept, slope, _ = result.x
    return slope, intercept


def envelope_label(metric, slope, plateau=0.0):
    name = METRICS[metric][0].split(' ')[0] + (' - E' if plateau else '')
    return f'line without 18.0M: {name} ~ N^{slope:+.3f}, doubling N: {(2 ** slope - 1) * 100:+.1f} %'


def sideways_positions(runs):
    """x of each run: its parameter count, moved a little within its size group (rounded to 2 digits)."""
    groups = {}
    for run in sorted(runs, key=lambda r: (r['kind'], r['name'])):
        groups.setdefault(float(f"{run['parameters']:.2g}"), []).append(run['name'])
    positions = {}
    for members in groups.values():
        offsets = np.linspace(-SPREAD, SPREAD, len(members)) if len(members) > 1 else [0.0]
        positions.update({name: offset for name, offset in zip(members, offsets)})
    return {r['name']: r['parameters'] * 10 ** positions[r['name']] for r in runs}


def draw_panel(axis, runs, x_of, metric, norm, plateau):
    """The score minus the plateau E of the law, log-log, with the envelope fitted on the same values."""
    for run in runs:
        x = np.full(len(run[metric]), x_of[run['name']])
        points = axis.scatter(x, run[metric] - plateau, c=run['samples'], cmap=SAMPLE_COLORS, norm=norm,
                              marker=MARKERS[run['kind']], s=34, edgecolors='#333333', linewidths=0.4, zorder=3)
    label, limits, _ = METRICS[metric]
    low, high = limits[0] - plateau, limits[1] - plateau
    ticks = [t for t in MaxNLocator(5).tick_values(low, high) if low <= t <= high]
    axis.set(xscale='log', yscale='log', ylim=(low, high),
             ylabel=f"{label.split(' ')[0]} - E, E = {plateau:.3f} (lower is better)")
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_yticklabels([f'{t:g}' for t in ticks])
    axis.grid(True, which='major', color='#e6e6e6', linewidth=0.6)
    note_off_axis(axis, runs, metric, limits[1])
    draw_envelope(axis, runs, metric, plateau)
    draw_laws(axis, runs, metric, plateau)
    return points


def draw_envelope(axis, runs, metric, plateau):
    slope, intercept = envelope_fit(runs, metric, plateau)
    sizes = np.geomspace(*ENVELOPE_RANGE, 30)
    axis.plot(sizes, np.exp(intercept) * sizes ** slope, color=GROUPS['align'][2], linewidth=2.2, zorder=2)
    minima = column_minima(runs, metric, plateau)
    axis.scatter([m[0] for m in minima], [m[1] for m in minima], marker='x', color='black', s=45, linewidths=1.6,
                 zorder=4)
    axis.set_title(envelope_label(metric, slope, plateau) + ' (solid; x: lowest stop of a column, at its size)',
                   loc='right', fontsize=8.5)


def draw_laws(axis, runs, metric, plateau):
    """The joint law of each loss (dashed): L_align at its most samples, against N; contrastive, one size."""
    laws = joint_laws(runs, metric)
    sizes = np.geomspace(*ENVELOPE_RANGE, 30)
    axis.plot(sizes, scaling_law.size_curve(laws['align'], sizes) - plateau, color=GROUPS['align'][2],
              linewidth=2.0, dashes=(5, 3), zorder=2)
    point = scaling_law.size_curve(laws['contrastive'], laws['contrastive']['n_range'][1]) - plateau
    axis.plot([1.65e7, 1.95e7], [point, point], color=GROUPS['contrastive'][2], linewidth=2.0, dashes=(5, 3), zorder=2)


def law_footnote(runs):
    """E and the joint laws, under the plots."""
    lines = ['Dashed: the joint law of the loss (one law for the samples, size and compute plots), at the most samples '
             'of the loss, minus E. E: the plateau of the joint law of L_align.']
    for metric in METRICS:
        laws = joint_laws(runs, metric)
        near = laws['align']['near_best']['E']
        lines.append(f"{METRICS[metric][0].split(' ')[0]}: L_align {scaling_law.law_text(laws['align'])}; contrastive "
                     f"{scaling_law.law_text(laws['contrastive'])} (N, D in millions). E from {near[0]:.2f} to "
                     f"{near[1]:.2f} fits about as well: the data does not fix E.")
    lines.append('Solid line: a column counts with a weight, the samples of its longest run over the most samples '
                 '(11.6M: 0.2, its runs saw at most 5.1M samples).')
    return '\n'.join(lines)


def note_off_axis(axis, runs, metric, top):
    values = np.concatenate([r[metric] for r in runs])
    axis.text(0.01, 0.02, f'{(values > top).sum()} of {len(values)} stops are above the frame', ha='left',
              transform=axis.transAxes, va='bottom', fontsize=8, color='#555555')


def style_size_axis(axis, x_values, sizes):
    """Ticks at the sizes of the runs; the points of a size spread a little around its tick."""
    axis.set_xlim(5e6, 2.1e7)
    axis.xaxis.set_major_locator(FixedLocator(sizes))
    axis.xaxis.set_minor_locator(FixedLocator([m * 1e6 for m in range(5, 10)] + [1e7, 2e7]))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xticklabels([f'{s / 1e6:.1f}M' for s in sizes])
    for panel in axis.figure.axes[:2]:
        panel.grid(True, which='minor', axis='x', color='#d0d0d0', linewidth=0.6, linestyle='--')
    axis.set_xlabel('model size (parameters, log scale; dashed lines every 1M from 5M to 10M, then 20M)')


def main():
    runs = all_scores()
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    x_of = sideways_positions(runs)
    samples = np.concatenate([r['samples'] for r in runs])
    norm = LogNorm(vmin=samples.min(), vmax=samples.max())
    figure, axes = plt.subplots(2, 1, figsize=(10, 12), dpi=150, sharex=True)
    plateau = plateaus(runs)
    points = [draw_panel(axis, runs, x_of, metric, norm, plateau[metric]) for axis, metric in zip(axes, METRICS)][-1]
    axes[1].text(0.0, -0.13, law_footnote(runs), transform=axes[1].transAxes, fontsize=8, color='#555555',
                 va='top')
    shapes = [Line2D([], [], marker=MARKERS[k], linestyle='', color='#888888', markeredgecolor='#333333',
                     label=NAMES[k]) for k in MARKERS]
    axes[0].legend(handles=shapes, loc='lower left', bbox_to_anchor=(0.62, 0.0), frameon=False)
    axes[0].tick_params(labelbottom=True)
    groups = {}
    for run in runs:
        groups.setdefault(float(f"{run['parameters']:.2g}"), []).append(run['parameters'])
    sizes = sorted(float(np.mean(members)) for members in groups.values())
    style_size_axis(axes[1], list(x_of.values()), sizes)
    figure.colorbar(points, ax=axes, label='training samples seen at the stop (steps x batch size)',
                    pad=0.02, aspect=40)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, bbox_inches='tight')
    print(OUT)


if __name__ == '__main__':
    main()
