"""The loss watch of the first steps of a run of cf#513: finite values and no sudden jump in each loss column.

For each column: the count of NaN or inf values, the min and the max, and the largest jump. A jump of a row is its value
minus the median of the 50 rows before it, over that median (from the row 51 on). It prints the values of the step
--at (the step-1k values), and the word BAD when a column has a NaN or inf value or a jump above --stop-jump.

    python3 loss_watch.py <losses CSV> [--columns loss,l_align,l_rep,sigreg_e,sigreg_h] [--at 1000] [--stop-jump 10]
"""
import argparse
import csv
import math
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--columns", default="loss,l_align,l_rep,sigreg_e,sigreg_h")
    ap.add_argument("--at", type=int, default=1000)
    ap.add_argument("--stop-jump", type=float, default=10.0)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    cols = [c for c in a.columns.split(",") if rows and c in rows[0]]
    print("%d rows (steps %s to %s); columns %s" % (len(rows), rows[0]["step"] if rows else "-",
                                                   rows[-1]["step"] if rows else "-", ", ".join(cols)))
    bad = False
    for c in cols:
        v = [float(r[c]) for r in rows]
        nonfinite = sum(1 for x in v if not math.isfinite(x))
        fin = [x for x in v if math.isfinite(x)]
        jump, at = 0.0, None
        for i in range(50, len(v)):
            if not math.isfinite(v[i]):
                continue
            med = statistics.median(x for x in v[i - 50:i] if math.isfinite(x))
            j = abs(v[i] - med) / max(abs(med), 1e-12)
            if j > jump:
                jump, at = j, rows[i]["step"]
        flag = nonfinite > 0 or jump > a.stop_jump
        bad = bad or flag
        print("  %-9s NaN or inf %d, min %.6g, max %.6g, largest jump %.3f (step %s)%s" % (
            c, nonfinite, min(fin) if fin else float("nan"), max(fin) if fin else float("nan"), jump, at,
            "  BAD" if flag else ""))
    row = next((r for r in rows if int(r["step"]) == a.at), None)
    if row:
        print("step %d: %s" % (a.at, ", ".join("%s %s" % (c, row[c]) for c in cols)))
    print("BAD" if bad else "OK")


if __name__ == "__main__":
    main()
