"""Figure 1: training loss of every Timestral-backbone run against the samples seen, log-log.
Top: the contrastive loss minus its minimum, each curve colored by the best GM-MASE of its run.
Bottom: L_align (its minimum is 0). Small black labels name the lowest curves."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).parent))
from folder_runs import folder_loss_runs, run_label, scored_runs
from timestral_runs import all_runs, log_binned

OUT = Path('/home/jupyter/cf_runs/timestral_curves/train_loss_loglog.png')
NO_SCORE_COLOR = '#c8c8c8'
SCORE_COLORS = LinearSegmentedColormap.from_list('score', ['#1f5fbf', '#9a9a9a', '#d7301f'])  # good, middle, bad
SCORE_NORM = Normalize(vmin=0.785, vmax=0.90, clip=True)
RED_HALF = (SCORE_NORM.vmin + SCORE_NORM.vmax) / 2  # a run above it is on the red half: bad, no label
TICK_CANDIDATES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20]
EARLY_DIP = (3e4, 4e5)  # samples of the early dip of the L_align curves
CONTRASTIVE_NAMES = {
    'timestral_query_tau03': 'tau 0.3, horizons 1 to 4, window 1,024 (stopped at step 22,848)',
    'timestral_dhf8_tau03': 'tau 0.3, horizons 1 to 8, window 1,024',
    'timestral_w4096_tau03': 'tau 0.3, weights 4 / 1 / 1',
    'timestral_w4096_tau03_sigrege01': 'tau 0.3, weights 4 / 0.1 / 1',
    'timestral_w4096_tau03_cw1': 'tau 0.3, weights 1 / 0.025 / 0.25',
    'timestral_w4096_tau03_cw1_dk07': 'tau 0.3, weights 1 / 0.025 / 0.25, DropKey 0.7',
    'timestral_w4096_tau25_cw1': 'tau 2.5, weights 1 / 0.025 / 0.25',
    'timestral_w4096_tau25_cw20': 'tau 2.5, weight 20',
    'timestral_w4096_tau25_cw20_ema_const': 'tau 2.5, weight 20, EMA fixed',
    'timestral_w4096_tau25_cw20_ema0': 'tau 2.5, weight 20, no teacher',
    'timestral_w4096_tau25_cw100': 'tau 2.5, weight 100',
    'timestral_w4096_tau25_cw20_matched': 'tau 2.5, weight 20, matched negatives',
    'timestral_w4096_tau25_cw20_matched_norep': 'tau 2.5, weight 20, matched negatives, no representation pair',
    'timestral_w4096_tau25_cw20_matched_norep_dk025': 'tau 2.5, weight 20, matched, no representation pair, DropKey 0.25',
    'timestral_w4096_tau25_cw20_norep_dk025': 'tau 2.5, weight 20, no representation pair, DropKey 0.25',
    'timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth': 'tau 2.5, synthetic rows only, window 8,192',
}
# More contrastive labels: run -> label position (samples, loss). The red curve at the top.
EXTRA_CONTRASTIVE_LABELS = {'timestral_dhf8_tau03': (1.2e2, 0.85)}
# Short names of older L_align runs; the other runs take their label (folder_runs.run_label)
ALIGN_NAMES = {
    'timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k': 'width 256, L_rep 1',
    'timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k': 'width 256, no L_rep',
    'timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k':
        '8 + 8 layers, width 192, L_rep 1',
    'timestral_w8192_align_rep1c_synth': 'synthetic rows only, window 8,192',
    'timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k':
        'width 256, 9 + 9 layers, muP, branch x 6/9',
    'timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k':
        'width 256, 9 + 9 layers,\nDepth-muP',
}
EARLY_GROUP_NOTE = ('lowest early: window 32,768, patch 16, batch 64,\nforecast blocks up to 1,024 values',
                    (1.2e2, 0.555))
# Label positions (samples, loss) of the lowest L_align curves, among the runs on the blue half
EARLY_POSITIONS = [(1.2e2, 0.535), (1.2e2, 0.51), (1.2e2, 0.487)]  # the lowest early dips, the highest dip first
LATE_POSITIONS = [(1.2e2, 0.405), (1.2e2, 0.425)]  # the lowest curve ends, the lowest first
# L_align runs with a label at their best stop (at the curve end with no score yet): run -> label position
END_LABELS = {'timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k':
              (1.5e6, 1.3),
              'timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k':
              (4e5, 1.15)}


def plain_log_ticks(axis, values):
    """Readable labels on a log axis that spans about a decade."""
    low, high = np.nanmin(values), np.nanmax(values)
    ticks = [t for t in TICK_CANDIDATES if low * 0.9 <= t <= high * 1.1]
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_yticklabels([f'{t:g}' for t in ticks])


def sparse_log_ticks(axis, candidates):
    low, high = axis.get_ylim()
    ticks = [t for t in candidates if low <= t <= high]
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.set_yticklabels([f'{t:g}' for t in ticks])


def marked_point(x, y, where):
    if where == 'end':
        return x[-1], y[-1]
    inside = (x > EARLY_DIP[0]) & (x < EARLY_DIP[1]) if where == 'early' else np.ones_like(x, bool)
    index = np.flatnonzero(inside)[np.argmin(y[inside])]
    return x[index], y[index]


def annotate(axis, point, text, position, alignment, coords='data'):
    axis.scatter(*point, s=10, color='black', zorder=4)
    start = {'left': (1, 0.5), 'right': (0, 0.5), 'center': (0.5, 1)}[alignment]  # the line leaves the text end
    axis.annotate(text, xy=point, xytext=position, textcoords=coords, ha=alignment, va='center', fontsize=7.5,
                  color='black', arrowprops=dict(arrowstyle='-', color='black', linewidth=0.5, shrinkA=2, shrinkB=2,
                                                 relpos=start))


def style_panel(axis, curves, ylabel, title):
    axis.set(xscale='log', yscale='log', ylabel=ylabel)
    axis.set_title(title, loc='left')
    axis.grid(True, which='both', color='#e6e6e6', linewidth=0.6)
    plain_log_ticks(axis, np.concatenate([y for _, y in curves.values()]))


def point_on_curve(curve, x_value):
    """The curve at x_value, by interpolation in log-log space."""
    x, y = curve
    return x_value, float(np.exp(np.interp(np.log(x_value), np.log(x), np.log(y))))


BEST_MARKER = dict(marker='D', s=20, color='black', edgecolors='white', linewidths=0.6, zorder=5)


def mark_best(axis, curves, best_samples):
    """A small black diamond on each curve at the stop with the best GM-MASE of its run."""
    points = {name: point_on_curve(curve, best_samples[name]) for name, curve in curves.items() if name in best_samples}
    for point in points.values():
        axis.scatter(*point, **BEST_MARKER)
    return points


def best_legend_handle():
    return Line2D([], [], marker='D', linestyle='', color='black', markeredgecolor='white', markersize=5)


def draw_contrastive(axis, colorbar_axis, runs, best_mase, best_samples):
    kept = [r for r in runs if r['kind'] == 'contrastive' and not np.isnan(r['minimum']).all()]
    curves = {r['name']: log_binned(r['samples'], r['loss'] - r['minimum']) for r in kept}
    taus = {r['name']: r['tau'] for r in kept}
    for name, (x, y) in sorted(curves.items(), key=lambda item: -best_mase[item[0]]):
        axis.plot(x, y, color=SCORE_COLORS(SCORE_NORM(best_mase[name])), linewidth=1.8, alpha=0.9)
        if taus[name] == 2.5:
            axis.plot(x, y, color='black', linewidth=0.9, linestyle=(0, (1, 2)))
    best_points = mark_best(axis, curves, best_samples)
    plain = Line2D([], [], color='#9a9a9a', linewidth=1.8)
    dots = Line2D([], [], color='black', linewidth=0.9, linestyle=(0, (1, 2)))
    axis.legend([plain, (plain, dots), best_legend_handle()], ['tau 0.3', 'tau 2.5', 'stop with the best GM-MASE of the run'],
                handler_map={tuple: HandlerTuple(ndivide=1)}, loc='upper right', frameon=False, fontsize=8)
    good = [name for name in curves if best_mase[name] <= RED_HALF]
    lowest = sorted(good, key=lambda name: curves[name][1][-1])[:3]
    for rank, name in enumerate(sorted(lowest, key=lambda name: -best_points[name][1])):
        text = f'{contrastive_name(name)} (best GM-MASE {best_mase[name]:.3f})'
        annotate(axis, best_points[name], text, (1.2e2, 0.034 * 0.84 ** rank), 'left')
    for name, position in EXTRA_CONTRASTIVE_LABELS.items():
        if name in best_points and best_mase[name] <= RED_HALF:
            text = f'{contrastive_name(name)} (best GM-MASE {best_mase[name]:.3f})'
            annotate(axis, best_points[name], text, position, 'left')
    style_panel(axis, curves, 'contrastive loss minus l_floor', f'contrastive loss ({len(curves)} runs)')
    sparse_log_ticks(axis, [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5])
    axis.set_ylim(bottom=0.019)
    score_colorbar(axis, colorbar_axis)


def contrastive_name(name):
    """The short name of a contrastive run: CONTRASTIVE_NAMES, else its label (folder_runs.run_label) without the
    name of the loss."""
    return CONTRASTIVE_NAMES.get(name) or run_label(name).replace('contrastive loss, ', '')


def score_colorbar(axis, colorbar_axis):
    colorbar = axis.figure.colorbar(plt.cm.ScalarMappable(SCORE_NORM, SCORE_COLORS), cax=colorbar_axis, extend='max')
    colorbar.set_label('best GM-MASE of the run (lower is better)')


def draw_align(axis, colorbar_axis, runs, best_mase, best_samples):
    curves = {r['name']: log_binned(r['samples'], r['loss']) for r in runs if r['kind'] == 'align'}
    worst_first = sorted(curves, key=lambda name: -best_mase.get(name, np.inf))
    for name in worst_first:
        color = SCORE_COLORS(SCORE_NORM(best_mase[name])) if name in best_mase else NO_SCORE_COLOR
        axis.plot(*curves[name], color=color, linewidth=1.5, alpha=0.9)
    best_points = mark_best(axis, curves, best_samples)
    no_score = Line2D([], [], color=NO_SCORE_COLOR, linewidth=1.5)
    axis.legend([best_legend_handle(), no_score], ['stop with the best GM-MASE of the run', 'no score yet'],
                loc='upper right', frameon=False, fontsize=8)
    score_colorbar(axis, colorbar_axis)
    note, position = EARLY_GROUP_NOTE
    axis.text(*position, note, ha='left', va='bottom', fontsize=7.5, color='black')
    for point, text, position, alignment in align_labels(curves, best_mase, best_points):
        annotate(axis, point, text, position, alignment)
    style_panel(axis, curves, 'training loss (L_align term)', f'L_align ({len(curves)} runs)')
    axis.set_ylim(bottom=0.38)


def align_labels(curves, best_mase, best_points):
    """The labels of the lowest L_align curves among the runs on the blue half: at their end (LATE_POSITIONS), in the
    early dip (EARLY_POSITIONS, the other runs), and the runs of END_LABELS at their best stop (best_points). Each
    label: (point of the curve, text, label position, alignment). A run of END_LABELS with no score yet has its label
    too, at the end of its curve."""
    good = [name for name in curves if best_mase.get(name, np.inf) <= RED_HALF]
    late = sorted(good, key=lambda name: curves[name][1][-1])[:len(LATE_POSITIONS)]
    dips = {name: marked_point(*curves[name], 'early') for name in good if name not in late and has_dip(curves[name])}
    early = sorted(sorted(dips, key=lambda name: dips[name][1])[:len(EARLY_POSITIONS)], key=lambda name: -dips[name][1])
    end = {name: (curves[name][0][-1], curves[name][1][-1]) for name in curves}
    placed = [(name, end[name], position, 'left') for name, position in zip(late, LATE_POSITIONS)]
    placed += [(name, dips[name], position, 'left') for name, position in zip(early, EARLY_POSITIONS)]
    placed += [(name, best_points.get(name, end[name]), position, 'center') for name, position in END_LABELS.items()
               if name in curves and name not in late and best_mase.get(name, -np.inf) <= RED_HALF]
    return [(point, f'{align_name(name)} ({score_text(best_mase, name)})', position, alignment)
            for name, point, position, alignment in placed]


def score_text(best_mase, name):
    return f'best GM-MASE {best_mase[name]:.3f}' if name in best_mase else 'no score yet'


def has_dip(curve):
    x, _ = curve
    return bool(((x > EARLY_DIP[0]) & (x < EARLY_DIP[1])).any())


def align_name(name):
    """The short name of an L_align run: ALIGN_NAMES, else its label without the name of the loss. An ablation run
    shows its row only."""
    label = ALIGN_NAMES.get(name) or run_label(name).replace('L_align, ', '')
    return 'ablation row' + label.partition('ablation row')[2] if 'ablation row' in label else label


def main():
    runs = all_runs() + folder_loss_runs()
    scores = scored_runs()
    best_mase = {r['name']: r['gm_mase'].min() for r in scores}
    best_samples = {r['name']: r['samples'][np.argmin(r['gm_mase'])] for r in scores}
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 13), dpi=150, gridspec_kw={'width_ratios': [1, 0.022], 'wspace': 0.04})
    axes[1, 0].sharex(axes[0, 0])
    draw_contrastive(axes[0, 0], axes[0, 1], runs, best_mase, best_samples)
    draw_align(axes[1, 0], axes[1, 1], runs, best_mase, best_samples)
    axes[1, 0].set_xlabel('training samples (steps x batch size)')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, bbox_inches='tight')
    print(OUT)


if __name__ == '__main__':
    main()
