"""Compare 2 scores of #513 configuration by configuration (round 4: a run of 4,096 values against the run of 1,024
values with the same loss, at one stop). For GM-MASE and GM-CRPS: the geometric mean of the ratios A / B over the
configurations of both files (equal to the ratio of the GM values, because the seasonal naive cancels), the count of
the configurations where A is lower, and the same for each term.

    python3 per_config_pair.py <all_results.csv of A> <all_results.csv of B> [label A] [label B]
"""
import csv
import math
import sys


def read(path):
    with open(path) as f:
        return {r["dataset"]: (float(r["eval_metrics/MASE[0.5]"]), float(r["eval_metrics/mean_weighted_sum_quantile_loss"]))
                for r in csv.DictReader(f)}


def main():
    a, b = read(sys.argv[1]), read(sys.argv[2])
    la = sys.argv[3] if len(sys.argv) > 3 else sys.argv[1]
    lb = sys.argv[4] if len(sys.argv) > 4 else sys.argv[2]
    common = sorted(set(a) & set(b))
    print(f"A: {la} ({len(a)} configurations); B: {lb} ({len(b)} configurations); {len(common)} in both")
    for i, metric in enumerate(("MASE", "CRPS")):
        logs = {c: math.log(a[c][i] / b[c][i]) for c in common if a[c][i] > 0 and b[c][i] > 0}
        terms = {}
        for c, x in logs.items():
            terms.setdefault(c.rsplit("/", 1)[1], []).append(x)
        parts = ", ".join(f"{t} {math.exp(sum(v) / len(v)):.3f} ({sum(x < 0 for x in v)} of {len(v)} lower)"
                          for t, v in sorted(terms.items()))
        print(f"{metric}: ratio A / B {math.exp(sum(logs.values()) / len(logs)):.4f}, A lower on "
              f"{sum(x < 0 for x in logs.values())} of {len(logs)}; {parts}")


if __name__ == "__main__":
    main()
