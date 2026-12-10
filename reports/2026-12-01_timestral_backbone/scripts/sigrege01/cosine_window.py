"""The alarm cosines of a run of cf#513 in one window of steps, for the run and its control, from the losses CSV files.

For each run: the mean of cos_latent and of cos_forecast over all the rows of the window, the same over the rows with no
mixup (mixup_applied = 0; the collapse alarm of run_norep_brief.md uses these rows), the largest cos_forecast of a row,
and the row counts. The CSV files of all the starts of a run are read (a later start replaces the rows of an earlier one).

    python3 cosine_window.py <lo> <hi> <cf dir> <run> [<control run>]
"""
import csv
import glob
import os
import sys


def rows(cf, run):
    out = {}
    for p in sorted(glob.glob(os.path.join(cf, run, "checkpoints", run + "*_losses.csv"))):
        for r in csv.DictReader(open(p)):
            out[int(r["step"])] = r
    return out


def main():
    lo, hi, cf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    print("Steps %d to %d (both included). Mean over all rows, and over the rows with mixup_applied = 0." % (lo, hi))
    for run in sys.argv[4:]:
        d = rows(cf, run)
        sel = [d[s] for s in range(lo, hi + 1) if s in d]
        if not sel:
            print("%s: no row in the window" % run)
            continue
        nomix = [r for r in sel if r.get("mixup_applied", "0") in ("0", "0.0", "False")]
        m = lambda rs, k: sum(float(r[k]) for r in rs) / len(rs) if rs else float("nan")
        print("%s: %d rows (%d with no mixup)" % (run, len(sel), len(nomix)))
        print("  cos_latent    all %.4f, no mixup %.4f" % (m(sel, "cos_latent"), m(nomix, "cos_latent")))
        print("  cos_forecast  all %.4f, no mixup %.4f, largest row %.4f" % (
            m(sel, "cos_forecast"), m(nomix, "cos_forecast"), max(float(r["cos_forecast"]) for r in sel)))


if __name__ == "__main__":
    main()
