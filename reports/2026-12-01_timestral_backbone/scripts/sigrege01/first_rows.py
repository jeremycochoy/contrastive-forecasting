"""The first-rows check of a new start of cf#513: the EMA rate, the loss formula, the l_joint identity and step 1 against a
compared run.

It reads the first N logged steps of the losses CSV of the new start. It prints the ema_tau values, the largest error of
loss = c x l_joint + e x sigreg_e + h x sigreg_h, the largest error of
l_joint = l_floor + gap_forecast + gap_latent + gap_negatives, the count of non-finite values, and the columns that are
equal or different at step 1 against the compared run. With the columns of --forecast-negatives matched (k_f, k_h,
negatives_f, negatives_h), it also prints the largest error of negatives_f + negatives_h = l_floor + gap_negatives, the
rows where k_f and k_h are not equal, and l_floor at step 1 against the compared run (log 2 more is expected).

    python3 first_rows.py --csv <new losses CSV> --name <run> --weights c,e,h --ref-csv <losses CSV> --ref-name <run>
        [--note "<what is the same and what is different>"] [--n 400]
"""
import argparse
import csv
import math

PARTS = ["l_floor", "gap_forecast", "gap_latent", "gap_negatives"]
COLS = ["loss", "l_joint", "cos_forecast", "cos_latent", "gap_forecast", "gap_latent", "l_floor", "gap_negatives",
        "sigreg_e", "sigreg_h", "ema_tau"]
MATCHED = ["k_f", "k_h", "negatives_f", "negatives_h"]


def rows(path, n):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append(r)
            if len(out) >= n:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", required=True, help="c,e,h")
    ap.add_argument("--ref-csv", required=True)
    ap.add_argument("--ref-name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    c, e, h = (float(x) for x in a.weights.split(","))
    new = rows(a.csv, a.n)
    ref = rows(a.ref_csv, 1)[0]
    first, last = new[0], new[-1]
    print("%s, the first %d logged steps" % (a.name, len(new)))
    taus = sorted({r["ema_tau"] for r in new})
    print("ema_tau: step %s %s, step %s %s; distinct values over these steps: %d (%s .. %s)" % (
        first["step"], first["ema_tau"], last["step"], last["ema_tau"], len(taus), taus[0], taus[-1]))
    err_loss = max(abs(float(r["loss"]) - (c * float(r["l_joint"]) + e * float(r["sigreg_e"]) + h * float(r["sigreg_h"])))
                   for r in new)
    err_id = max(abs(float(r["l_joint"]) - sum(float(r[p]) for p in PARTS)) for r in new)
    print("largest |loss - (%g x l_joint + %g x sigreg_e + %g x sigreg_h)|: %.3g" % (c, e, h, err_loss))
    print("largest |l_joint - (l_floor + gap_forecast + gap_latent + gap_negatives)|: %.3g" % err_id)
    print("largest |gap_latent|: %.3g (0 with --representation-pair false)" % max(abs(float(r["gap_latent"])) for r in new))
    bad = sum(1 for r in new for k in COLS[:-1] if not math.isfinite(float(r[k])))
    print("non-finite values in %d columns: %d" % (len(COLS) - 1, bad))
    for k in ("cos_forecast", "cos_latent"):
        v = [float(r[k]) for r in new]
        print("%-13s min %.6f, max %.6f, step 1 %.6g, last %.6g" % (k, min(v), max(v), v[0], v[-1]))
    same = [k for k in COLS if first[k] == ref[k]]
    diff = ["%s (this run %s, %s %s)" % (k, first[k], a.ref_name, ref[k]) for k in COLS if first[k] != ref[k]]
    print("step 1 against %s%s:" % (a.ref_name, (" (" + a.note + ")") if a.note else ""))
    print("  equal at step 1: %s" % (", ".join(same) or "none"))
    print("  different at step 1: %s" % ("; ".join(diff) or "none"))
    print("step-1 losses: loss %s, l_joint %s, sigreg_e %s, sigreg_h %s" % (
        first["loss"], first["l_joint"], first["sigreg_e"], first["sigreg_h"]))
    if all(k in first for k in MATCHED):  # --forecast-negatives matched (code 656ccc9d): the 2 sides of the negatives
        err_neg = max(abs(float(r["negatives_f"]) + float(r["negatives_h"]) - float(r["l_floor"])
                          - float(r["gap_negatives"])) for r in new)
        rel = [abs(float(r["k_f"]) - float(r["k_h"])) / max(float(r["k_h"]), 1e-12) for r in new]
        print("largest |negatives_f + negatives_h - (l_floor + gap_negatives)|: %.3g" % err_neg)
        print("k_f and k_h: step 1 %s and %s; rows with a relative difference above 1e-6: %d of %d (largest %.3g)" % (
            first["k_f"], first["k_h"], sum(1 for d in rel if d > 1e-6), len(new), max(rel)))
        print("l_floor at step 1: this run %s, %s %s, difference %.4f (log 2 = %.4f)" % (
            first["l_floor"], a.ref_name, ref["l_floor"], float(first["l_floor"]) - float(ref["l_floor"]), math.log(2)))


if __name__ == "__main__":
    main()
