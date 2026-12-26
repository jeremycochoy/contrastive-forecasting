"""Figure 4: the head score against the compute C = 6 N D, log-log, with one envelope fit for each loss.
Two measures of the data D: the samples (rows of the batches), and the float values (samples x window).
Each loss: its runs, except its 18.0M column (pale: old settings, no target, but the fits stay below them). The fit: the law E + K / C^s of this plot alone, at or below each
point of its loss, whose largest relative gap to the record stops is the smallest (envelope.PLOT_RULE).
Dashed, left column only: the joint law of each loss (envelope.LAW_RULE), its lowest value at each C = 6 N D."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
import shifted_axis
from envelope import GROUPS, LEFT_OUT, fit_points, group_of, joint_laws, laws_title, plot_law, plot_law_value
from folder_runs import scored_runs
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_compute_loglog.png')
SETTINGS = Path(__file__).parent / 'run_settings.json'
MEASURES = {'samples': 'D = samples', 'values': 'D = float values (samples x window)'}
X_NAMES = {'samples': 'C', 'values': 'C values'}  # the units of the law of each plot (envelope.X_UNITS)
METRICS = {'gm_mase': ('GM-MASE', (0.762, 1.04)), 'gm_crps': ('GM-CRPS', (0.528, 0.71))}  # label, y limits


def run_windows(runs):
    """The window of each run: the float values of one sample."""
    settings = {**json.loads(SETTINGS.read_text()), **{r['name']: r['setting'] for r in runs if 'setting' in r}}
    return {r['name']: settings[r['name']]['args'].get('window') or 1024 for r in runs}


def compute(run, measure, windows):
    """C = 6 N D at each stop of a run."""
    data = run['samples'] * (windows[run['name']] if measure == 'values' else 1)
    return 6.0 * run['parameters'] * data


def draw_runs(axis, runs, measure, metric, windows):
    for run in runs:
        group = group_of(run)
        color = GROUPS[group][1] if group else LEFT_OUT[run['kind']]
        axis.plot(compute(run, measure, windows), run[metric], color=color, linewidth=0.9, marker='o',
                  markersize=3, alpha=0.8 if group else 0.6, zorder=2 if group else 1)


def draw_envelopes(axis, runs, measure, metric, windows):
    """The law of this plot for each loss, and its joint law with D = samples. Returns {loss: law of this plot}."""
    laws = {}
    for group, (_, _, line_color) in GROUPS.items():
        (x, y), floor = fit_points(runs, group, lambda r: compute(r, measure, windows), metric)
        laws[group] = plot_law(x, y, floor, X_NAMES[measure])
        span = np.geomspace(x.min() / 1.3, x.max() * 1.3, 60)
        axis.plot(span, plot_law_value(laws[group], span), color=line_color, linewidth=2.4, zorder=3)
        if measure == 'samples':
            law = joint_laws(runs, metric)[group]
            span = scaling_law.compute_span(law, span)
            axis.plot(span, scaling_law.compute_curve(law, span), color=line_color,
                      linewidth=2.0, dashes=(5, 3), zorder=3)
        axis.scatter(*laws[group]['records'], marker='x', color='black', s=45, linewidths=1.6, zorder=4)
    return laws


def panel_plateau(runs, metric, measure, laws):
    """E of the y axis of a panel: the lowest plateau of the laws drawn in it (shifted_axis.py). The joint laws are
    drawn with D = samples only."""
    drawn = [*laws.values(), *(joint_laws(runs, metric).values() if measure == 'samples' else [])]
    return shifted_axis.axis_plateau(drawn)


def y_limits(runs, metric, plateau):
    """The frame of a panel: the top of METRICS, and a bottom a little under the lowest stop."""
    _, (bottom, top) = METRICS[metric]
    return shifted_axis.frame(min(r[metric].min() for r in runs), plateau, bottom, top, margin=0.03)


def style(axis, measure, metric, laws, plateau, limits):
    label, _ = METRICS[metric]
    axis.set(xscale='log', ylabel=f'{label} (lower is better)\n{shifted_axis.spacing_text(plateau)}',
             xlabel=f'compute C = 6 N D, {MEASURES[measure]}')
    shifted_axis.apply(axis, plateau, limits)
    axis.grid(True, which='major', color='#e6e6e6', linewidth=0.6)
    axis.set_title(f'{label}: ' + laws_title(laws), loc='left', fontsize=9)
    handles = [Line2D([], [], color=c, marker='o', markersize=3, linewidth=0.9, label=f'runs: {n}')
               for n, c, _ in GROUPS.values()]
    handles += [Line2D([], [], color=LEFT_OUT[kind], marker='o', markersize=3, linewidth=0.9,
                       label=f'{GROUPS[kind][0]} at 18.0M: no target, the fits stay below') for kind in GROUPS]
    handles += [Line2D([], [], color=d, linewidth=2.4, label=f"law of this plot: {n.split(',')[0]}") for n, _, d in GROUPS.values()]
    if measure == 'samples':
        handles += [Line2D([], [], color=d, linewidth=2.0, dashes=(5, 3), label=f"joint law: {n.split(',')[0]}")
                    for n, _, d in GROUPS.values()]
    handles += [Line2D([], [], color='black', marker='x', linestyle='', label='record stops: the targets of the fits')]
    axis.legend(handles=handles, loc='upper right', fontsize=7.5, frameon=True, framealpha=0.9, edgecolor='#dddddd')


def main():
    runs = scored_runs()
    windows = run_windows(runs)
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    figure, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=150)
    for row, metric in enumerate(METRICS):
        for col, measure in enumerate(MEASURES):
            draw_runs(axes[row, col], runs, measure, metric, windows)
            laws = draw_envelopes(axes[row, col], runs, measure, metric, windows)
            plateau = panel_plateau(runs, metric, measure, laws)
            style(axes[row, col], measure, metric, laws, plateau, y_limits(runs, metric, plateau))
    figure.tight_layout()
    figure.savefig(OUT, bbox_inches='tight')
    print(OUT)


if __name__ == '__main__':
    main()
