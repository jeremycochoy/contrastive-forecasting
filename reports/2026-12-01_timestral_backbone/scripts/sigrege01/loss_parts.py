"""The weighted parts of the training loss of 2 runs of cf#513 (a new run and a reference), as means over the same
step ranges.

The loss of a step is c x l_joint + w_e x sigreg_e + w_h x sigreg_h (train.py: c = --contrastive-weight, 4 by default,
the weight of the pooled contrastive term of --query-tokens; w_e = --sigreg-e; w_h = --sigreg-h). Give the weights of
each run as "c,w_e,w_h". The script checks this formula on each row of each CSV, and prints the largest difference to
the logged loss.
Defaults: the new run timestral_w4096_tau03_sigrege01 (4, 0.1, 1) and the reference timestral_w4096_tau03 (4, 1, 1).

The CSVs: the losses CSV of each start of a run (<run>_losses.csv, then <run>_r<n>_losses.csv), joined by step: a
later start replaces the rows of an earlier start from its first step on. A .csv.gz file also works.
    python3 loss_parts.py <new run CSV> [<more CSVs>] --ref <ref CSV> [<more ref CSVs>] [--new-weights 4,0.1,1]
        [--ref-weights 4,1,1] [--new-name new] [--ref-name ref] [--out <txt>]
"""
import argparse
import csv
import gzip
import io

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


def weights(text):
    c, e, h = (float(x) for x in text.split(","))
    return {"joint": c, "e": e, "h": h}


def parts(row, w):
    """(loss, c x l_joint, w_e x sigreg_e, w_h x sigreg_h) of one row."""
    return (float(row["loss"]), w["joint"] * float(row["l_joint"]), w["e"] * float(row["sigreg_e"]),
            w["h"] * float(row["sigreg_h"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("new", nargs="+")
    p.add_argument("--ref", nargs="+", required=True)
    p.add_argument("--new-weights", default="4,0.1,1")
    p.add_argument("--ref-weights", default="4,1,1")
    p.add_argument("--new-name", default="new")
    p.add_argument("--ref-name", default="ref")
    p.add_argument("--out")
    a = p.parse_args()
    runs = {a.new_name: (rows_of(a.new), weights(a.new_weights)), a.ref_name: (rows_of(a.ref), weights(a.ref_weights))}
    width = max(len(n) for n in runs)
    empty = [n for n, (rows, _) in runs.items() if not rows]
    if empty:  # a run with no logged step yet: no table
        text = f"no logged step yet: {', '.join(empty)}"
        print(text)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        return
    lines = []
    for name, (rows, w) in runs.items():
        worst = max(abs(lo - (j + e + h)) for lo, j, e, h in (parts(r, w) for r in rows.values()))
        lines.append(f"{name}: {len(rows)} steps ({min(rows)} to {max(rows)}); weights c {w['joint']:g}, w_e "
                     f"{w['e']:g}, w_h {w['h']:g}; largest |loss - (c x l_joint + w_e x sigreg_e + w_h x sigreg_h)| "
                     f"over all steps: {worst:.2e}")
    last = min(max(rows) for rows, _ in runs.values())
    lines.append(f"Means over the steps of each range, up to step {last} (the last step of both runs):")
    lines.append(f"{'steps':>15} | {'run':>{width}} | {'loss':>8} | {'c x l_joint':>11} | {'w_e x SIGReg(e)':>15} | "
                 f"{'w_h x SIGReg(h)':>15} | {'l_joint':>8} | {'SIGReg(e)':>9} | {'SIGReg(h)':>9}")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if lo > last:
            break
        top = min(hi - 1, last)
        for name, (rows, w) in runs.items():
            sel = [parts(rows[s], w) + (float(rows[s]["l_joint"]), float(rows[s]["sigreg_e"]),
                                        float(rows[s]["sigreg_h"])) for s in range(lo, top + 1) if s in rows]
            m = [sum(x[i] for x in sel) / len(sel) for i in range(7)]
            lines.append(f"{f'{lo}-{top}':>15} | {name:>{width}} | {m[0]:8.3f} | {m[1]:11.3f} | {m[2]:15.3f} | "
                         f"{m[3]:15.4f} | {m[4]:8.4f} | {m[5]:9.3f} | {m[6]:9.4f}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
