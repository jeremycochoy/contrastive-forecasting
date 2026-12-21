"""Figure 4: the head score against the compute C = 6 N D, log-log, with one envelope fit for each loss.
Two measures of the data D: the samples (rows of the batches), and the float values (samples x window).
L_align: the runs of 6.5M to 11.6M parameters (its 18.0M runs are gray and stay out of the fit). Contrastive
loss: its runs, which all have 18.0M parameters. The fit: the line in log-log space at or below each point of its
loss, with a slope of 0 or less, whose largest gap to the record stops is the smallest (envelope.LINE_RULE).
Dashed, left column only: the joint law of each loss (envelope.LAW_RULE), its lowest value on the line 6 N D = C."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
from envelope import GROUPS, LEFT_OUT, envelope_fit, group_of, joint_laws
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT, all_scores

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_compute_loglog.png')
SETTINGS = Path(__file__).parent / 'run_settings.json'
MEASURES = {'samples': 'D = samples', 'values': 'D = float values (samples x window)'}
METRICS = {'gm_mase': ('GM-MASE', (0.775, 0.98), [0.8, 0.85, 0.9, 0.95]),
           'gm_crps': ('GM-CRPS', (0.54, 0.69), [0.55, 0.6, 0.65])}
def compute(run, measure, windows):
    """C = 6 N D at each stop of a run."""
    data = run['samples'] * (windows[run['name']] if measure == 'values' else 1)
    return 6.0 * run['parameters'] * data


def group_points(runs, group, measure, metric, windows):
    members = [r for r in runs if group_of(r) == group]
    return (np.concatenate([compute(r, measure, windows) for r in members]),
            np.concatenate([r[metric] for r in members]))


def draw_runs(axis, runs, measure, metric, windows):
    for run in runs:
        group = group_of(run)
        color = GROUPS[group][1] if group else LEFT_OUT
        axis.plot(compute(run, measure, windows), run[metric], color=color, linewidth=0.9, marker='o',
                  markersize=3, alpha=0.8 if group else 0.6, zorder=2 if group else 1)


def draw_envelopes(axis, runs, measure, metric, windows):
    """The line of each loss, and its joint law with D = samples. Returns {loss: slope}."""
    slopes = {}
    for group, (_, _, line_color) in GROUPS.items():
        x, y = group_points(runs, group, measure, metric, windows)
        slope, intercept, records = envelope_fit(x, y)
        span = np.geomspace(x.min() / 1.3, x.max() * 1.3, 60)
        axis.plot(span, np.exp(intercept + slope * np.log(span)), color=line_color, linewidth=2.4, zorder=3)
        if measure == 'samples':
            axis.plot(span, scaling_law.compute_curve(joint_laws(runs, metric)[group], span), color=line_color,
                      linewidth=2.0, dashes=(5, 3), zorder=3)
        axis.scatter(*records, marker='x', color='black', s=45, linewidths=1.6, zorder=4)
        slopes[group] = slope
    return slopes


def style(axis, measure, metric, slopes):
    label, limits, ticks = METRICS[metric]
    axis.set(xscale='log', yscale='log', ylim=limits, ylabel=f'{label} (lower is better)',
             xlabel=f'compute C = 6 N D, {MEASURES[measure]}')
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_yticklabels([f'{t:g}' for t in ticks])
    axis.grid(True, which='major', color='#e6e6e6', linewidth=0.6)
    axis.set_title(f"{label}: L_align ~ C^{slopes['align']:+.4f}, contrastive ~ C^{slopes['contrastive']:+.4f}",
                   loc='left', fontsize=10)
    handles = [Line2D([], [], color=c, marker='o', markersize=3, linewidth=0.9, label=f'runs: {n}')
               for n, c, _ in GROUPS.values()]
    handles += [Line2D([], [], color=LEFT_OUT, marker='o', markersize=3, linewidth=0.9,
                       label='L_align at 18.0M, not in the fit')]
    handles += [Line2D([], [], color=d, linewidth=2.4, label=f"line of this plot: {n.split(',')[0]}") for n, _, d in GROUPS.values()]
    if measure == 'samples':
        handles += [Line2D([], [], color=d, linewidth=2.0, dashes=(5, 3), label=f"joint law: {n.split(',')[0]}")
                    for n, _, d in GROUPS.values()]
    handles += [Line2D([], [], color='black', marker='x', linestyle='', label='record stops: the targets of the fits')]
    axis.legend(handles=handles, loc='upper right', fontsize=7.5, frameon=True, framealpha=0.9, edgecolor='#dddddd')


def main():
    runs = all_scores()
    settings = json.loads(SETTINGS.read_text())
    windows = {r['name']: settings[r['name']]['args'].get('window') or 1024 for r in runs}
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    figure, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=150)
    for row, metric in enumerate(METRICS):
        for col, measure in enumerate(MEASURES):
            draw_runs(axes[row, col], runs, measure, metric, windows)
            style(axes[row, col], measure, metric, draw_envelopes(axes[row, col], runs, measure, metric, windows))
    figure.tight_layout()
    figure.savefig(OUT, bbox_inches='tight')
    print(OUT)


if __name__ == '__main__':
    main()
