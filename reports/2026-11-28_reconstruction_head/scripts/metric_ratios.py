"""The ratio of two variations over the 97 configs, with bootstrap intervals.

For each config, the metric of a variation is the geometric mean over its
3 head seeds (results/per_config/). The ratio of two variations is the
geometric mean over the configs of the per-config ratio. The Seasonal Naive
factor is in the two terms of a ratio, so it cancels. The 95% interval comes
from 10,000 bootstrap samples of the configs (seed 0). Writes
results/metric_ratios.csv.

Usage: python3 metric_ratios.py [--out <report folder>]
"""
import argparse
import csv
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (20260722, 20260723, 20260724)
COLUMNS = {"gm_mase": "eval_metrics/MASE[0.5]",
           "gm_crps": "eval_metrics/mean_weighted_sum_quantile_loss"}
PAIRS = (("block_wide_k3", "block_wide"), ("block", "block_wide"))
TERMS = (None, "short", "medium", "long")
SAMPLES = 10000


def read_metric(folder, variation, column):
    """``{config: geometric mean over the head seeds}`` of one variation."""
    logs = {}
    for seed in SEEDS:
        (path,) = folder.glob(f"*_{variation}_s{seed}_all_results.csv")
        with open(path) as f:
            for row in csv.DictReader(f):
                logs.setdefault(row["dataset"], []).append(
                    math.log(float(row[column])))
    return {c: math.exp(statistics.fmean(x)) for c, x in logs.items()}


def interval(logs, rng):
    """The 95% interval of the geometric mean, over bootstrap samples."""
    means = sorted(statistics.fmean(rng.choices(logs, k=len(logs)))
                   for _ in range(SAMPLES))
    return (math.exp(means[round(0.025 * (SAMPLES - 1))]),
            math.exp(means[round(0.975 * (SAMPLES - 1))]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    out = p.parse_args(argv).out
    folder = out / "results" / "per_config"
    rng = random.Random(0)
    lines = []
    for top, bottom in PAIRS:
        for metric, column in COLUMNS.items():
            a = read_metric(folder, top, column)
            b = read_metric(folder, bottom, column)
            for term in TERMS:
                configs = [c for c in a if term is None
                           or c.split("/")[2] == term]
                logs = [math.log(a[c] / b[c]) for c in configs]
                low, high = interval(logs, rng)
                lines.append({
                    "ratio": f"{top} / {bottom}", "metric": metric,
                    "term": term or "all", "configs": len(configs),
                    "value": f"{math.exp(statistics.fmean(logs)):.4f}",
                    "low": f"{low:.4f}", "high": f"{high:.4f}"})
    path = out / "results" / "metric_ratios.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    print(path)


if __name__ == "__main__":
    main()
