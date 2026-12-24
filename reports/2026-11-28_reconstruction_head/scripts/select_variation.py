"""Apply the selection rule of EXECUTION_LOG.md to results/trial_variations.csv.

The candidates are the four non-linear heads. The one with the lowest mean
GM-Relative MASE (3 head seeds) is the reference. A candidate ties with the
reference when the difference of their means is smaller than the larger of
their two standard deviations. Among the tied ones, the head with the fewest
parameters is selected, then the lower K. Writes results/selection.txt.

Usage: python3 select_variation.py [--out <report folder>]
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANDIDATES = {"block": 0, "block_wide": 0, "block_k3": 3, "block_wide_k3": 3}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    results = p.parse_args(argv).out / "results"
    with open(results / "trial_variations.csv") as f:
        rows = {r["variation"]: r for r in csv.DictReader(f)}
    mean = {v: float(rows[v]["gm_mase"]) for v in CANDIDATES}
    std = {v: float(rows[v]["gm_mase_std"]) for v in CANDIDATES}
    params = {v: int(rows[v]["params"]) for v in CANDIDATES}
    best = min(CANDIDATES, key=mean.get)
    tied = {}
    lines = [f"the lowest mean: {best} {mean[best]:.4f}", "",
             "variation        params    K  mean     std      difference  limit    tie"]
    for v, k in CANDIDATES.items():
        diff = mean[v] - mean[best]
        limit = max(std[v], std[best])
        tied[v] = v == best or diff < limit
        lines.append(f"{v:<15}  {params[v]:<8}  {k}  {mean[v]:.4f}   {std[v]:.4f}   "
                     f"{diff:.4f}      {limit:.4f}   {'yes' if tied[v] else 'no'}")
    selected = min((v for v in CANDIDATES if tied[v]),
                   key=lambda v: (params[v], CANDIDATES[v]))
    lines += ["", f"selected: {selected} ({params[selected]:,} parameters, K = {CANDIDATES[selected]})"]
    text = "\n".join(lines) + "\n"
    (results / "selection.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
