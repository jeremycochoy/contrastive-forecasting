"""The weighted parts of the training loss of timestral_w4096_tau03_sigrege01 (cf#513) and of the reference
timestral_w4096_tau03, as means over the same step ranges.

The loss of a step is 4 x l_joint + w_e x sigreg_e + w_h x sigreg_h: w_e = 0.1 for the new run (--sigreg-e 0.1) and 1
for the reference, w_h = 1 for both (train.py: the pooled term of --query-tokens has 4 times the weight of l_joint).
The script checks this formula on each row of each CSV, and prints the largest difference to the logged loss.

The CSVs: the losses CSV of each start of a run (<run>_losses.csv, then <run>_r<n>_losses.csv), joined by step: a
later start replaces the rows of an earlier start from its first step on. A .csv.gz file also works.
    python3 loss_parts.py <new run CSV> [<more CSVs of the new run>] --ref <ref CSV> [<more ref CSVs>] [--out <txt>]
"""
import argparse
import csv
import gzip
import io

WEIGHTS = {"new": {"joint": 4.0, "e": 0.1, "h": 1.0}, "ref": {"joint": 4.0, "e": 1.0, "h": 1.0}}
EDGES = [1, 1001, 5001, 10001, 15001, 20001, 25001, 30001, 40001, 50001, 60001, 75001, 90001, 100001, 125001, 150001,
         166001]


def rows_of(paths):
    """{step: row} of the CSVs in start order: a later start replaces the rows from its first step on."""
    out = {}
    for path in paths:
        raw = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
        with raw as f:
            rows = list(csv.DictReader(io.StringIO(f.read())))
        if not rows:
            continue
        first = int(rows[0]["step"])
        out = {s: r for s, r in out.items() if s < first}
        out.update({int(r["step"]): r for r in rows})
    return out


def parts(row, w):
    """(loss, 4 x l_joint, w_e x sigreg_e, w_h x sigreg_h) of one row."""
    return (float(row["loss"]), w["joint"] * float(row["l_joint"]), w["e"] * float(row["sigreg_e"]),
            w["h"] * float(row["sigreg_h"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("new", nargs="+")
    p.add_argument("--ref", nargs="+", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    runs = {"new": rows_of(a.new), "ref": rows_of(a.ref)}
    lines = []
    for name, rows in runs.items():
        worst = max(abs(lo - (j + e + h)) for lo, j, e, h in (parts(r, WEIGHTS[name]) for r in rows.values()))
        lines.append(f"{name}: {len(rows)} steps ({min(rows)} to {max(rows)}); weights {WEIGHTS[name]}; largest "
                     f"|loss - (4 x l_joint + w_e x sigreg_e + w_h x sigreg_h)| over all steps: {worst:.2e}")
    last = min(max(rows) for rows in runs.values())
    lines.append(f"Means over the steps of each range, up to step {last} (the last step of both runs):")
    lines.append(f"{'steps':>15} | {'run':>3} | {'loss':>8} | {'4 x l_joint':>11} | {'w_e x SIGReg(e)':>15} | "
                 f"{'SIGReg(h)':>9} | {'SIGReg(e) raw':>13}")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if lo > last:
            break
        top = min(hi - 1, last)
        for name, rows in runs.items():
            sel = [parts(rows[s], WEIGHTS[name]) + (float(rows[s]["sigreg_e"]),)
                   for s in range(lo, top + 1) if s in rows]
            m = [sum(x[i] for x in sel) / len(sel) for i in range(5)]
            lines.append(f"{f'{lo}-{top}':>15} | {name:>3} | {m[0]:8.3f} | {m[1]:11.3f} | {m[2]:15.3f} | "
                         f"{m[3]:9.4f} | {m[4]:13.3f}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
