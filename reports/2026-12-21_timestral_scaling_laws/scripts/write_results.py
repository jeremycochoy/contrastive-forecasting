"""The numbers of the report: the joint law of each loss and score, the law of each plot, the gaps of the size and
compute curves of L_align at each plateau E, and the samples for a D2Z run of each model config. The samples follow
samples ~ N^(alpha / beta) from the D2Z runs of width 192 with 8+8 layers (80k steps at batch 256), with alpha / beta
of the GM-MASE law of L_align, and with alpha / beta = 1. Writes results/joint_laws.txt,
results/plateau_profile.csv and results/training_length.csv."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
from envelope import fit_points, joint_laws, law_inputs, plot_law, plot_law_text
from plot_timestral_compute import X_NAMES, compute, run_windows
from folder_runs import scored_runs
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / 'results'
CONFIGS = [(192, 6, 6495819), (192, 8, 8601099), (256, 6, 11531339), (256, 8, 15273291), (320, 6, 17990475),
           (320, 8, 23832715), (384, 6, 25893963), (384, 8, 34307019), (512, 6, 45987915), (512, 8, 60938827)]
ANCHOR = (8601099, 80000 * 256)  # width 192, 8+8 layers: 80k D2Z steps at batch 256
PLATEAUS = {'gm_mase': np.round(np.arange(0.70, 0.7651, 0.005), 3), 'gm_crps': np.round(np.arange(0.50, 0.5341, 0.002), 3)}


def law_lines(runs, windows):
    views = {'samples plot': (lambda r: r['samples'], 'D')}
    views.update({f'compute plot, D = {m}': (lambda r, m=m: compute(r, m, windows), X_NAMES[m]) for m in X_NAMES})
    for metric in ('gm_mase', 'gm_crps'):
        for group, law in joint_laws(runs, metric).items():
            near = {k: v for k, v in law['near_best'].items() if not law['one_size'] or k in ('E', 'beta')}
            ratio = '' if law['one_size'] else (
                f"; alpha / beta {law['alpha'] / law['beta']:.3f}; a = gamma / alpha {law['gamma'] / law['alpha']:.3f}"
                f"; largest gap of the size plot {law['gaps']['size'] * 100:.2f} %, of the compute plot "
                f"{law['gaps']['compute'] * 100:.2f} %; curves: {scaling_law.curves_text(law)} (C in 10^12)")
            yield (f"{metric} {group}: {scaling_law.law_text(law)} (N, D in millions); largest gap "
                   f"{law['largest_gap'] * 100:.2f} %{ratio}; about as well: "
                   + ', '.join(f'{k} {lo:.3g} to {hi:.3g}' for k, (lo, hi) in near.items())
                   + (f". {law['note']}" if 'note' in law else ''))
            for view, (x_of_run, x_name) in views.items():
                (x, y), floor = fit_points(runs, group, x_of_run, metric)
                law = plot_law(x, y, floor, x_name)
                yield (f"    law of the {view}: {plot_law_text(law)}; largest gap {law['largest_gap'] * 100:.2f} %; "
                       f"E from {law['E_range'][0]:.3f} to {law['E_range'][1]:.3f} fits about as well")


def profile_rows(runs):
    """For each E of PLATEAUS with gamma < alpha: the gaps of the size and compute curves and the exponents."""
    for metric, plateaus in PLATEAUS.items():
        inputs, floor = law_inputs(runs, 'align', metric), law_inputs(runs, 'align', metric, aimed=False)
        for e, size_gap, compute_gap, alpha, gamma, beta, a in scaling_law.plateau_profile(*inputs, plateaus, floor):
            yield [metric, round(e, 3), round(100 * size_gap, 2), round(100 * compute_gap, 2), round(alpha, 3),
                   round(gamma, 3), round(beta, 3), round(a, 3), round(alpha / beta, 3)]


def length_rows(ratio):
    """For each config: samples and D2Z steps at batch 256, with the ratio alpha / beta of the law, and with 1."""
    n0, d0 = ANCHOR
    for width, layers, n in CONFIGS:
        best, equal = d0 * (n / n0) ** ratio, d0 * n / n0
        yield [width, f'{layers}+{layers}', n, round(best), round(best / 256), round(equal), round(equal / 256)]


def main():
    runs = scored_runs()
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'joint_laws.txt').write_text('\n'.join(law_lines(runs, run_windows(runs))) + '\n')
    law = joint_laws(runs, 'gm_mase')['align']
    with open(OUT / 'training_length.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['width', 'layers', 'parameters', 'samples_law', 'steps_b256_law', 'samples_exponent_1',
                         'steps_b256_exponent_1'])
        writer.writerows(length_rows(law['alpha'] / law['beta']))
    with open(OUT / 'plateau_profile.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['score', 'E', 'size_gap_percent', 'compute_gap_percent', 'alpha', 'gamma', 'beta', 'a',
                         'alpha_over_beta'])
        writer.writerows(profile_rows(runs))
    print(OUT)


if __name__ == '__main__':
    main()
