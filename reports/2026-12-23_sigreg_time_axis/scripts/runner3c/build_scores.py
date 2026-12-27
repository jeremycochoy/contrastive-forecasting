"""cf#528 run 3c (build_scores.py of runs 2 to 3b): results/<run>/scores.csv of the report folder, with the columns of the
[S64] scores.csv (score_table.py of cf#513: one row for each summary.txt of <run dir>/eval/<k>k/<label>_<sha8>/gift_eval_results/).
Then the table of each stop beside the rows of 4 other runs and [S64] of their scores.csv (a missing file: no row), with the
differences (the run minus [S64]). Run 3c: the others are runs 3b, 3, 2 and 1. Run 3b: runs 3, 2 and 1, and no fourth.
    python3 build_scores.py <elisa run dir> <[S64] scores.csv> <out scores.csv> <name> <name:scores.csv> [...]
"""
import csv
import os
import sys

sys.path.insert(0, "/tmp/contrastive-forecasting-528/reports/2026-12-01_timestral_backbone/scripts/box")
from score_table import run_scores  # noqa: E402

COLUMNS = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs", "short_gm_mase", "short_gm_crps",
           "medium_gm_mase", "medium_gm_crps", "long_gm_mase", "long_gm_crps"]


def table(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(int(r["stop_k"]), r["decode"]): (float(r["gm_mase"]), float(r["gm_crps"])) for r in csv.DictReader(f)}


def main(run_dir, s64_csv, out_csv, name, *others):
    order = {"ts": 0, "ts_c8192": 1, "ts_c1024": 2}   # the row order of the [S64] scores.csv
    rows = sorted(run_scores(run_dir), key=lambda r: (r[0], order.get(r[1], 9), r[1], r[2]))
    run = os.path.basename(os.path.normpath(run_dir))
    s64 = table(s64_csv)
    refs = [(o.split(":", 1)[0], table(o.split(":", 1)[1])) for o in others]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for k, d, sha, m, c, n, t in rows:
            w.writerow([run, k, d, sha, m, c, n] + [x for term in ("short", "medium", "long") for x in t.get(term, ("", ""))[:2]])
    nan = (float("nan"), float("nan"))
    print(f"{out_csv}: {len(rows)} rows")
    head = " ".join(f"{r:>7}" for r, _ in refs)
    print(f"{'stop':>5} {'label':>9} {'GM-MASE ' + name:>15} {head} {'[S64]':>7} {'diff':>8} {'GM-CRPS ' + name:>15} {head} "
          f"{'[S64]':>7} {'diff':>8}  (diff: {name} minus [S64])")
    for k, d, sha, m, c, n, t in rows:
        bm, bc = s64.get((k, d), nan)
        ms = " ".join(f"{tab.get((k, d), nan)[0]:7.4f}" for _, tab in refs)
        cs = " ".join(f"{tab.get((k, d), nan)[1]:7.4f}" for _, tab in refs)
        print(f"{k:>4}k {d:>9} {m:15.4f} {ms} {bm:7.4f} {m - bm:+8.4f} {c:15.4f} {cs} {bc:7.4f} {c - bc:+8.4f}  ({n} configs)")


if __name__ == "__main__":
    main(*sys.argv[1:])
