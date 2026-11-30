"""The GM-MASE gap of ``block_wide`` to the control head, by horizon.

For each config, the ratio is the MASE of ``block_wide`` (geometric mean
over its 3 head seeds, results/per_config/) divided by the MASE of the
control head. The rows of the output: one for each horizon in patches of
16 values, one for all the configs, and then the same without the config
of the largest ratio in the 1-patch horizon. ``share`` is the part of the
log of the full gap that the row carries. Writes results/horizon_gap.csv.

The per-config table of the control head is not in the repository. Give it
with ``--control`` (the default is its folder on elisa).

Usage: python3 horizon_gap.py [--control <all_results.csv>] [--out <folder>]
"""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO), str(HERE)]

from compile_trial import CONTROL, horizon_patches  # noqa: E402
from metric_ratios import read_metric  # noqa: E402

COLUMN = "eval_metrics/MASE[0.5]"


def read_control(path):
    """``{config: MASE}`` of the control head (one seed)."""
    with open(path) as f:
        return {row["dataset"]: float(row[COLUMN])
                for row in csv.DictReader(f)}


def line(scope, logs, total):
    """One row: the geometric mean of the ratios, and their share of the
    log of the full gap."""
    return {"scope": scope, "configs": len(logs),
            "ratio": f"{math.exp(statistics.fmean(logs)):.4f}",
            "share": f"{sum(logs) / total:.2f}"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--control", type=Path,
                   default=CONTROL / "gift" / "all_results.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    head = read_metric(a.out / "results" / "per_config", "block_wide", COLUMN)
    control = read_control(a.control)
    logs = {c: math.log(head[c] / control[c]) for c in head}
    total = sum(logs.values())
    groups = {}
    for config in logs:
        groups.setdefault(horizon_patches(config), []).append(config)
    outlier = max(groups[min(groups)], key=logs.get)
    lines = [line(f"horizon {h} patches", [logs[c] for c in configs], total)
             for h, configs in sorted(groups.items())]
    lines += [
        line("all", list(logs.values()), total),
        line(f"{outlier} alone", [logs[outlier]], total),
        line(f"horizon {min(groups)} patches without it",
             [logs[c] for c in groups[min(groups)] if c != outlier], total),
        line("all without it",
             [x for c, x in logs.items() if c != outlier], total)]
    path = a.out / "results" / "horizon_gap.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    print(path)


if __name__ == "__main__":
    main()
