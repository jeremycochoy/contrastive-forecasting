"""The scores of score.py of the old code and of the new code on one head (scores.sh), compared (cf#513, the head speed
round): the 2 lines of summary.txt with GM-MASE and GM-CRPS of the 97 configurations, and the largest relative
difference of MASE[0.5] and of the CRPS (mean_weighted_sum_quantile_loss) of one configuration.
    python3 score_compare.py out/score/old_full out/score/new_full
"""
import csv
import sys


def rows(folder):
    with open(f"{folder}/all_results.csv") as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm_lines(folder):
    with open(f"{folder}/summary.txt") as f:
        return [line.strip() for line in f if line.startswith(("GM-MASE (97", "GM-CRPS (97"))]


old, new = sys.argv[1:3]
a, b = rows(old), rows(new)
print(f"{old}: {len(a)} configurations; {new}: {len(b)} configurations; the same names: {set(a) == set(b)}")
for line_a, line_b in zip(gm_lines(old), gm_lines(new)):
    print(f"old {line_a} | new {line_b}")
for column in ("eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"):
    diffs = {name: abs(float(b[name][column]) - float(a[name][column])) / abs(float(a[name][column])) for name in a}
    worst = max(diffs, key=diffs.get)
    same = sum(a[name][column] == b[name][column] for name in a)
    print(f"{column}: the same text in {same} of {len(a)} configurations, the largest relative difference "
          f"{diffs[worst]:.1e} ({worst})")
