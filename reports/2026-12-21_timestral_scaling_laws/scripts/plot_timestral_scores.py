"""Figure 2: GIFT-Eval GM-MASE and GM-CRPS of the head at each stop against the samples seen, log-log.
All runs in each panel. The color of a point gives the optimizer steps at that stop."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
import shifted_axis
from envelope import GROUPS, fit_points, joint_laws, law_notes, laws_title, plot_law, plot_law_value
from folder_runs import run_label, scored_runs
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT, load_details

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_samples_loglog.png')
# Blue, green, yellow (viridis without its darkest and lightest ends).
STEP_COLORS = LinearSegmentedColormap.from_list('steps', plt.cm.viridis(np.linspace(0.12, 0.92, 256)))
STEP_NORM = LogNorm(vmin=1e4, vmax=1.7e5)
STEP_TICKS = [1e4, 2e4, 4e4, 8e4, 1.66e5]
MARKERS = {'align': 'o', 'contrastive': '^'}
NAMES = {'align': 'L_align', 'contrastive': 'contrastive loss'}
METRICS = {  # column: (axis label, y limits)
    'gm_mase': ('GM-MASE on GIFT-Eval (lower is better)', (0.745, 1.10)),
    'gm_crps': ('GM-CRPS on GIFT-Eval (lower is better)', (0.515, 0.79)),
}


def draw_run(axis, run, metric):
    x, y, steps = run['samples'], run[metric], run['steps']
    segments = np.stack([np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])], axis=1)
    lines = LineCollection(segments, cmap=STEP_COLORS, norm=STEP_NORM, linewidth=1.6, alpha=0.9)
    lines.set_array(np.sqrt(steps[:-1] * steps[1:]))
    axis.add_collection(lines)
    return axis.scatter(x, y, c=steps, cmap=STEP_COLORS, norm=STEP_NORM, marker=MARKERS[run['kind']],
                        s=38, edgecolors='#333333', linewidths=0.4, zorder=3)


def note_off_axis(axis, runs, metric, top):
    """Name the runs above the y limit in an empty corner, with their range. A folder run with an ablation row shows
    that row only."""
    labels = {name: run['label'] for name, run in load_details()['runs'].items()}
    def short(name):
        label = labels.get(name) or run_label(name)
        return 'ablation row' + label.partition('ablation row')[2] if 'ablation row' in label else label
    lines = [f"{short(r['name'])}, {NAMES[r['kind']]} ({r[metric].min():.2f} to {r[metric].max():.2f})"
             for r in runs if r[metric].min() > top]
    if lines:
        axis.text(0.01, 0.98, 'Above the axis: ' + '\n'.join(lines), transform=axis.transAxes, va='top', fontsize=8,
                  color='#555555')


def add_marker_legend(figure, colorbar):
    """One legend of the markers for both panels, right of the colorbar: no run line goes under it."""
    shapes = [Line2D([], [], marker=MARKERS[k], linestyle='', color='#888888', markeredgecolor='#333333',
                     label=NAMES[k]) for k in MARKERS]
    colorbar.ax.apply_aspect()  # else the box is the one before the colorbar shrinks to its aspect
    box = colorbar.ax.get_position()
    figure.legend(handles=shapes, loc='upper left', bbox_to_anchor=(box.x1 + 0.07, box.y1), frameon=False)


def y_limits(runs, metric, plateau):
    """The frame of a panel: the top of METRICS, and a bottom a little under the lowest stop."""
    _, (bottom, top) = METRICS[metric]
    return shifted_axis.frame(min(r[metric].min() for r in runs), plateau, bottom, top, margin=0.03)


def style_panel(axis, runs, metric, plateau):
    """A log x axis, and a y axis spaced as log(score - plateau), numbered with the score (shifted_axis.py)."""
    label, _ = METRICS[metric]
    axis.set(xscale='log', ylabel=f'{label}\n{shifted_axis.spacing_text(plateau)}')
    shifted_axis.apply(axis, plateau, y_limits(runs, metric, plateau))
    axis.grid(True, which='both', color='#e6e6e6', linewidth=0.6)


def panel_laws(runs, metric):
    """The law of this plot of each loss (envelope.PLOT_RULE) and the joint law of each loss."""
    plot_laws = {}
    for group in GROUPS:
        (x, y), floor = fit_points(runs, group, lambda r: r['samples'], metric)
        plot_laws[group] = plot_law(x, y, floor, 'D')
    return plot_laws, joint_laws(runs, metric)


def draw_panel(axis, runs, metric):
    points = [draw_run(axis, run, metric) for run in runs][-1]
    axis.autoscale_view()
    plot_laws, laws = panel_laws(runs, metric)
    style_panel(axis, runs, metric, shifted_axis.axis_plateau([*plot_laws.values(), *laws.values()]))
    note_off_axis(axis, runs, metric, METRICS[metric][1][1])
    draw_envelopes(axis, runs, metric, plot_laws, laws)
    return points


def draw_envelopes(axis, runs, metric, plot_laws, laws):
    """For each loss, in its color: the law of this plot (solid) and the joint law (dashed), envelope.py."""
    for group, (_, _, color) in GROUPS.items():
        (x, _), _ = fit_points(runs, group, lambda r: r['samples'], metric)
        span = np.geomspace(x.min() / 1.3, x.max() * 1.3, 60)
        axis.plot(span, plot_law_value(plot_laws[group], span), color=color, linewidth=2.6, zorder=4)
        known = scaling_law.samples_span(laws[group])
        axis.plot(known, scaling_law.samples_curve(laws[group], known), color=color, linewidth=2.2, dashes=(5, 3),
                  zorder=4)
        axis.scatter(*plot_laws[group]['records'], marker='x', color='black', s=50, linewidths=1.8, zorder=5)
    axis.set_title('laws of this plot: ' + laws_title(plot_laws), loc='right', fontsize=9)


def law_footnote(figure, runs):
    """The joint law of each loss and score, under the plots."""
    lines = ['Solid: the law of this plot, E + K / D^s fitted on this plot alone. Dashed: the joint law of the loss '
             '(N, D in millions). L_align: fitted on the size and compute plots only, drawn here along the '
             'compute-optimal line C = 6 N D. Contrastive loss: the same rule; with one size, the law at that '
             'size.']
    for metric in METRICS:
        laws = joint_laws(runs, metric)
        lines.append(f"{METRICS[metric][0].split(' ')[0]}: " + '; '.join(
            f"{NAMES[g]} {scaling_law.law_text(law)}" + ('' if law['one_size'] else
                                                         f", here {law['E']:.3f} + {law['B_samples']:.3g} / D^{law['beta']:.3g}")
            for g, law in laws.items()))
    lines.append(shifted_axis.NOTE)
    lines.append('x: the record stops, which the law of this plot targets. The data does not fix E: see the hover of '
                 'the page.')
    if law_notes(runs):
        lines.append(law_notes(runs))
    figure.text(0.08, 0.035, '\n'.join(lines), fontsize=8, color='#333333', va='top')


def add_step_colorbar(figure, axes, points):
    colorbar = figure.colorbar(points, ax=axes, label='optimizer steps at the stop', pad=0.02, aspect=40)
    colorbar.ax.yaxis.set_minor_locator(NullLocator())
    colorbar.set_ticks(STEP_TICKS, labels=[f'{t / 1000:.0f}k' for t in STEP_TICKS])
    return colorbar


def main():
    runs = scored_runs()
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    figure, axes = plt.subplots(2, 1, figsize=(11, 13), dpi=150, sharex=True)
    points = [draw_panel(axis, runs, metric) for axis, metric in zip(axes, METRICS)][-1]
    axes[0].tick_params(labelbottom=True)
    axes[1].set_xlabel('training samples (steps x batch size)')
    samples = np.concatenate([run['samples'] for run in runs])
    axes[1].set_xlim(samples.min() / 1.25, samples.max() * 1.25)
    add_marker_legend(figure, add_step_colorbar(figure, axes, points))
    law_footnote(figure, runs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, bbox_inches='tight')
    print(OUT)


if __name__ == '__main__':
    main()
