"""Compare the multivariate score of a stop with its univariate score (cf#513, L_align runs with --covariates).

The multivariate score (score.py --mode multivariate --copy-from the univariate all_results.csv) scores again only the
configurations with more than one variate. It copies the univariate row of each other configuration. This script
counts the configurations with a value of their own: the MASE of all_results.csv differs at full precision. It also
counts the lines "(copied)" of score.log, and the configurations with another 4-decimal Relative value of
summary.txt. Relative = MASE / SN_MASE. GM-MASE of summary.txt is the geometric mean of Relative.
The table lists each configuration with a value of their own, the largest ratio first. The script also gives the
GM of Relative without the configuration of the largest ratio.
    python3 mv_vs_univariate.py <results folder of the run> <step in thousands> <score code> > mv_vs_univariate_<k>k.txt
"""
import csv
import math
import os
import re
import sys

OUTLIER = "bitbrains_fast_storage/5T/long"


def summary(path):
    """Read summary.txt: the rows (MASE, SN_MASE, Relative) and the GM-MASE line."""
    rows, gm = {}, None
    for line in open(path):
        m = re.match(r"^(\S+/\S+/\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$", line)
        if m:
            rows[m.group(1)] = tuple(float(x) for x in m.group(2, 3, 4))
        m = re.match(r"^GM-MASE \((\d+) configs\): ([\d.]+)", line)
        if m:
            gm = float(m.group(2))
    return rows, gm


def mase(path):
    """Read the MASE column of all_results.csv at full precision."""
    return {r["dataset"]: float(r["eval_metrics/MASE[0.5]"]) for r in csv.DictReader(open(path))}


def gm(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


folder, k, sha = sys.argv[1], int(sys.argv[2]), sys.argv[3]
run = os.path.basename(os.path.normpath(folder))
uni, mv = f"eval/{k}k/b4_{sha}", f"eval/{k}k/b4_mv_{sha}"
su, gm_u = summary(os.path.join(folder, uni, "summary.txt"))
sm, gm_m = summary(os.path.join(folder, mv, "summary.txt"))
mu, mm = mase(os.path.join(folder, uni, "all_results.csv")), mase(os.path.join(folder, mv, "all_results.csv"))
copied = sum(1 for line in open(os.path.join(folder, mv, "score.log")) if "(copied)" in line)
names = sorted(su)
n = len(names)
own = [c for c in names if mu[c] != mm[c]]
rel4 = [c for c in names if su[c][2] != sm[c][2]]


def ratio(c):
    """Relative of the multivariate mode over Relative of the univariate mode, from the full-precision MASE."""
    return (mm[c] / sm[c][1]) / (mu[c] / su[c][1])


print(f"The {k}k stop of {run} (code {sha}): the multivariate score ({mv},")
print(f"score.py --mode multivariate --copy-from the univariate all_results.csv) against the univariate score ({uni}).")
print("The values are the columns of summary.txt: MASE, the MASE of the seasonal naive forecast (SN_MASE), and Relative =")
print(f"MASE / SN_MASE. GM-MASE of summary.txt is the geometric mean of Relative over the {n} configurations.")
print()
print(f"GM-MASE (summary.txt): univariate {gm_u:.4f}, multivariate {gm_m:.4f}")
print(f"Recomputed from the Relative column: univariate {gm([su[c][2] for c in names]):.4f}, "
      f"multivariate {gm([sm[c][2] for c in names]):.4f}")
print(f"Configurations with a value of their own in the multivariate mode (MASE of all_results.csv at full precision): "
      f"{len(own)} of {n}. The other {n - len(own)} copy their univariate row (score.log: {copied} lines \"(copied)\").")
print(f"Configurations with another 4-decimal Relative value in summary.txt: {len(rel4)} of {n}.")
print(f"GM of Relative over the {len(own)} with a value of their own: univariate {gm([su[c][2] for c in own]):.4f}, "
      f"multivariate {gm([sm[c][2] for c in own]):.4f}")
rest = [c for c in names if c != OUTLIER]
print(f"GM of Relative with no {OUTLIER} ({len(rest)} configurations): univariate {gm([su[c][2] for c in rest]):.4f}, "
      f"multivariate {gm([sm[c][2] for c in rest]):.4f}")
top = max(own, key=ratio)
rest_top = [c for c in names if c != top]
print(f"GM of Relative with no {top}, the configuration of the largest ratio ({len(rest_top)} configurations): "
      f"univariate {gm([su[c][2] for c in rest_top]):.4f}, multivariate {gm([sm[c][2] for c in rest_top]):.4f}")
print()
print(f"{'configuration':<44}{'MASE u':>8}{'MASE mv':>10}{'SN u':>10}{'SN mv':>10}{'Rel mv/u':>10}")
for c in sorted(own, key=ratio, reverse=True):
    print(f"{c:<44}{su[c][0]:>8.4f}{sm[c][0]:>10.4f}{su[c][1]:>10.4f}{sm[c][1]:>10.4f}{ratio(c):>10.2f}")
