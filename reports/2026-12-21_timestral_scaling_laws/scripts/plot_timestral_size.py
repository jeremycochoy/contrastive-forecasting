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
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
from envelope import GROUPS, OUT_OF_FIT, joint_laws, law_notes
from folder_runs import scored_runs
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_size_loglog.png')
SAMPLE_COLORS = LinearSegmentedColormap.from_list('samples', plt.cm.plasma(np.linspace(0.0, 0.9, 256)))
MARKERS = {'align': 'o', 'contrastive': '^'}
NAMES = {'align': 'L_align', 'contrastive': 'contrastive loss'}
X_LIMITS = (2.6e5, 6.5e7)
SPREAD = 0.012  # half width of the sideways spread of the runs of one size, in decades
METRICS = {  # column: (axis label, y limits, y ticks)
    'gm_mase': ('GM-MASE on GIFT-Eval (lower is better)', (0.765, 0.95), None),
    'gm_crps': ('GM-CRPS on GIFT-Eval (lower is better)', (0.529, 0.645), None),
}


def plateaus(runs):
    """E of the joint law of L_align for each score (envelope.joint_laws). The data does not fix E."""
    return {m: joint_laws(runs, m)['align']['E'] for m in METRICS}


def y_range(values, metric, plateau):
    """The frame of a panel in score minus E: the top of METRICS, and a bottom under the lowest stop. The plot is
    about the bottom of each column."""
    _, (bottom, top), _ = METRICS[metric]
    above = np.asarray(values) - plateau
    return min(bottom - plateau, above[above > 0].min() / 1.25), top - plateau


def column_minima(runs, metric, plateau=0.0):
    """The lowest score minus the plateau of each L_align size column but 18.0M, as (parameters, value, weight).
    Weight: the samples of the longest run of the column over the most samples of all the columns."""
    best, longest = {}, {}
    for run in runs:
        group, j = float(f"{run['parameters']:.2g}"), int(np.argmin(run[metric]))
        if group == OUT_OF_FIT or run['kind'] != 'align':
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


def envelope_range(runs):
    """The sizes of the line: the fitted columns, a little wider."""
    sizes = [n for n, _, _ in column_minima(runs, 'gm_mase')]
    return min(sizes) / 1.15, max(sizes) * 1.15


def weights_text(runs):
    """The weight of each fitted column, for example '0.37M 0.2, 6.5M 1'."""
    return ', '.join(f'{size_text(n)} {w:.2g}' for n, _, w in column_minima(runs, 'gm_mase'))


def log_ticks(low, high):
    """Ticks of a log axis within (low, high): 1, 1.5, 2, 3, 5 and 7 times a power of 10, more on a short axis."""
    short = np.log10(high / low) < 0.6
    multipliers = (1, 1.2, 1.4, 1.6, 1.8, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9) if short else (1, 1.5, 2, 3, 5, 7)
    steps = [m * 10.0 ** e for e in range(-4, 2) for m in multipliers]
    return [round(t, 6) for t in steps if low <= t <= high]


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
    low, high = y_range(np.concatenate([r[metric] for r in runs]), metric, plateau)
    ticks = log_ticks(low, high)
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
    sizes = np.geomspace(*envelope_range(runs), 40)
    axis.plot(sizes, np.exp(intercept) * sizes ** slope, color=GROUPS['align'][2], linewidth=2.2, zorder=2)
    minima = column_minima(runs, metric, plateau)
    axis.scatter([m[0] for m in minima], [m[1] for m in minima], marker='x', color='black', s=45, linewidths=1.6,
                 zorder=4)
    axis.set_title(envelope_label(metric, slope, plateau) + ' (solid; x: lowest stop of a column, at its size)',
                   loc='right', fontsize=8.5)


def draw_laws(axis, runs, metric, plateau):
    """The joint law of each loss (dashed): L_align along the compute-optimal line, against N; contrastive, its one
    size, at its most samples."""
    laws = joint_laws(runs, metric)
    sizes = np.geomspace(*envelope_range(runs), 40)
    axis.plot(sizes, scaling_law.size_curve(laws['align'], sizes) - plateau, color=GROUPS['align'][2],
              linewidth=2.0, dashes=(5, 3), zorder=2)
    contrastive = laws['contrastive']
    span = contrastive_span(contrastive)
    axis.plot(span, scaling_law.size_curve(contrastive, span) - plateau, color=GROUPS['contrastive'][2], linewidth=2.0,
              dashes=(5, 3), zorder=2)


def contrastive_span(law):
    """The sizes of the contrastive law: a short dash at its one size, or its sizes, a little wider."""
    low, high = law['n_range']
    return np.geomspace(low / 1.08, high * 1.08, 2 if law['one_size'] else 40)


def law_footnote(runs):
    """E and the joint laws, under the plots."""
    contrastive = joint_laws(runs, 'gm_mase')['contrastive']
    how = ('the same rule, drawn along its compute-optimal line' if scaling_law.two_plots(contrastive)
           else 'its one size, at its most samples')
    lines = ['Dashed: the joint law of the loss minus E. L_align: fitted on the size and compute plots only, drawn here '
             f'along the compute-optimal line. Contrastive loss: {how}. E: the plateau of the joint law of L_align.']
    for metric in METRICS:
        laws = joint_laws(runs, metric)
        near = laws['align']['near_best']['E']
        lines.append(f"{METRICS[metric][0].split(' ')[0]}: L_align {scaling_law.law_text(laws['align'])}; contrastive "
                     f"{scaling_law.law_text(laws['contrastive'])} (N, D in millions). E from {near[0]:.2f} to "
                     f"{near[1]:.2f} fits about as well: the data does not fix E.")
    lines.append('Solid line: a column counts with a weight, the samples of its longest run over the most samples: '
                 + weights_text(runs) + '.')
    if law_notes(runs):
        lines.append(law_notes(runs))
    return '\n'.join(lines)


def note_off_axis(axis, runs, metric, top):
    values = np.concatenate([r[metric] for r in runs])
    axis.text(0.01, 0.02, f'{(values > top).sum()} of {len(values)} stops are above the frame', ha='left',
              transform=axis.transAxes, va='bottom', fontsize=8, color='#555555')


def tick_texts(sizes, line_break='\n', close=1.4):
    """The labels of the size ticks. A size within a factor close of the size before it goes one line lower, so that
    the labels of near sizes (17.0M and 18.0M) do not overlap."""
    texts, low = [], False
    for k, size in enumerate(sizes):
        low = k > 0 and size / sizes[k - 1] < close and not low
        texts.append(line_break + size_text(size) if low else size_text(size))
    return texts


def size_text(n):
    """A model size in millions: 0.37M and 1.45M, then one decimal (6.5M, 11.5M)."""
    return f'{n / 1e6:.2f}M' if n < 2e6 else f'{n / 1e6:.1f}M'


def style_size_axis(axis, x_values, sizes):
    """Ticks at the sizes of the runs; the points of a size spread a little around its tick."""
    axis.set_xlim(*X_LIMITS)
    axis.xaxis.set_major_locator(FixedLocator(sizes))
    grid = [m * 10 ** e for e in (5, 6, 7) for m in range(1, 10)]
    axis.xaxis.set_minor_locator(FixedLocator([g for g in grid if X_LIMITS[0] <= g <= X_LIMITS[1]]))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xticklabels(tick_texts(sizes))
    for panel in axis.figure.axes[:2]:
        panel.grid(True, which='minor', axis='x', color='#d0d0d0', linewidth=0.6, linestyle='--')
    axis.set_xlabel('model size (parameters, log scale; dashed lines at 0.3M to 0.9M, 1M to 9M, 10M to 60M)')


def main():
    runs = scored_runs()
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    x_of = sideways_positions(runs)
    samples = np.concatenate([r['samples'] for r in runs])
    norm = LogNorm(vmin=samples.min(), vmax=samples.max())
    figure, axes = plt.subplots(2, 1, figsize=(10, 12), dpi=150, sharex=True)
    plateau = plateaus(runs)
    points = [draw_panel(axis, runs, x_of, metric, norm, plateau[metric])
              for axis, metric in zip(axes, METRICS)][-1]
    # The footnote starts under the x label, which goes lower when the size labels take 2 lines.
    axes[1].annotate(law_footnote(runs), xy=(0.0, 0.0), xycoords=(axes[1].transAxes, axes[1].xaxis.label),
                     xytext=(0, -8), textcoords='offset points', fontsize=8, color='#555555', va='top')
    shapes = [Line2D([], [], marker=MARKERS[k], linestyle='', color='#888888', markeredgecolor='#333333',
                     label=NAMES[k]) for k in MARKERS]
    axes[0].legend(handles=shapes, loc='lower left', bbox_to_anchor=(0.0, 0.06), frameon=False)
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
