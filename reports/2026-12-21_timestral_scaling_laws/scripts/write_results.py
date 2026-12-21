"""The numbers of the report: the joint law of each loss and score, the line of each plot, and the samples for a
D2Z run of each model config (the joint law of L_align: samples ~ N^(alpha / beta), from the D2Z runs of width 192
with 8+8 layers, 80k steps at batch 256). Writes results/joint_laws.txt and results/training_length.csv."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scaling_law
from envelope import GROUPS, envelope_fit, joint_laws, law_inputs
from timestral_configs import size_facts, train_logs
from timestral_runs import RUN_ROOT, all_scores

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / 'results'
CONFIGS = [(192, 6, 6495819), (192, 8, 8601099), (256, 6, 11531339), (256, 8, 15273291), (320, 6, 17990475),
           (320, 8, 23832715), (384, 6, 25893963), (384, 8, 34307019), (512, 6, 45987915), (512, 8, 60938827)]
ANCHOR = (8601099, 80000 * 256)  # width 192, 8+8 layers: 80k D2Z steps at batch 256


def law_lines(runs):
    for metric in ('gm_mase', 'gm_crps'):
        for group, law in joint_laws(runs, metric).items():
            near = {k: v for k, v in law['near_best'].items() if not law['one_size'] or k in ('E', 'beta')}
            ratio = '' if law['one_size'] else f"; alpha / beta {law['alpha'] / law['beta']:.2f}"
            yield (f"{metric} {group}: {scaling_law.law_text(law)} (N, D in millions); largest gap "
                   f"{law['largest_gap'] * 100:.2f} %{ratio}; about as well: "
                   + ', '.join(f'{k} {lo:.3g} to {hi:.3g}' for k, (lo, hi) in near.items()))
            n, d, y = law_inputs(runs, group, metric)
            yield f"    line of the samples plot: {metric} ~ D^{envelope_fit(d, y)[0]:+.4f}"


def length_rows():
    n0, d0 = ANCHOR
    for width, layers, n in CONFIGS:
        low, high = d0 * n / n0, d0 * (n / n0) ** 2
        yield [width, f'{layers}+{layers}', n, round(low), round(low / 256), round(high), round(high / 256)]


def main():
    runs = all_scores()
    for run in runs:
        run['parameters'] = size_facts(train_logs(RUN_ROOT / run['name']))['parameters']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'joint_laws.txt').write_text('\n'.join(law_lines(runs)) + '\n')
    with open(OUT / 'training_length.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['width', 'layers', 'parameters', 'samples_exponent_1', 'steps_b256_exponent_1',
                         'samples_exponent_2', 'steps_b256_exponent_2'])
        writer.writerows(length_rows())
    print(OUT)


if __name__ == '__main__':
    main()
