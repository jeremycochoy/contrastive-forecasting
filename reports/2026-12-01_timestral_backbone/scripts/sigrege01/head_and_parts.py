"""The check of a stop of cf#513 that scores far from the other runs: the head training loss and the loss columns.

For each run, it prints the head training loss of the stop (logs/head_<k>k.log of the results folder: the first logged
step, step 5,000 and the last step, and the count of NaN or Inf lines), and the mean of the loss columns of the
trainer in each step window (the losses CSV files of the run on elisa, all starts).

    python3 head_and_parts.py <k> <results dir> <cf dir> <run> [<run> ...] [--windows 9001-10000,24001-25000]
"""
import argparse
import csv
import glob
import os
import re

COLS = ["l_joint", "cos_forecast", "cos_latent", "gap_forecast", "gap_latent", "gap_negatives", "l_floor", "sigreg_e",
        "sigreg_h"]


def head_lines(path):
    rows = []
    bad = 0
    for line in open(path):
        if re.search(r"\b(nan|inf)\b", line, re.I):
            bad += 1
        m = re.match(r"^\[ *(\d+)\] loss=([0-9.eE+-]+)", line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2))))
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("results")
    ap.add_argument("cf")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--windows", default="9001-10000,24001-25000")
    a = ap.parse_args()
    print("Head training loss of the %dk stop (logs/head_%dk.log):" % (a.k, a.k))
    for run in a.runs:
        p = os.path.join(a.results, run, "logs", "head_%dk.log" % a.k)
        if not os.path.exists(p):
            print("  %s: no head log" % run)
            continue
        rows, bad = head_lines(p)
        pick = [r for r in rows if r[0] in (rows[0][0], 5000)] + [rows[-1]]
        print("  %s: %s; NaN or Inf lines: %d" % (run, ", ".join("step %d loss %.4f" % r for r in pick), bad))
    print("Mean of the loss columns of the trainer:")
    for run in a.runs:
        data = {}
        for p in sorted(glob.glob(os.path.join(a.cf, run, "checkpoints", run + "*_losses.csv"))):
            for r in csv.DictReader(open(p)):
                data[int(r["step"])] = r
        for w in a.windows.split(","):
            lo, hi = (int(x) for x in w.split("-"))
            sel = [data[s] for s in data if lo <= s <= hi]
            if sel:
                print("  %s, steps %d-%d: %s" % (run, lo, hi, ", ".join(
                    "%s %.4f" % (c, sum(float(r[c]) for r in sel) / len(sel)) for c in COLS)))


if __name__ == "__main__":
    main()
