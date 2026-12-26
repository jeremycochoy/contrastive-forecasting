"""cf#528: results/<run>/scores.csv of the report folder, with the columns of the [S64] scores.csv (score_table.py of cf#513:
one row for each summary.txt of <run dir>/eval/<k>k/<label>_<sha8>/gift_eval_results/). Then the table of each stop beside
the [S64] rows of its scores.csv, with the differences (new minus [S64]).
    python3 build_scores.py <elisa run dir> <[S64] scores.csv> <out scores.csv>
"""
import csv
import os
import sys

sys.path.insert(0, "/tmp/contrastive-forecasting-528/reports/2026-12-01_timestral_backbone/scripts/box")
from score_table import run_scores  # noqa: E402

COLUMNS = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs", "short_gm_mase", "short_gm_crps",
           "medium_gm_mase", "medium_gm_crps", "long_gm_mase", "long_gm_crps"]


def main(run_dir, s64_csv, out_csv):
    order = {"ts": 0, "ts_c8192": 1, "ts_c1024": 2}   # the row order of the [S64] scores.csv
    rows = sorted(run_scores(run_dir), key=lambda r: (r[0], order.get(r[1], 9), r[1], r[2]))
    run = os.path.basename(os.path.normpath(run_dir))
    with open(s64_csv) as f:
        s64 = {(int(r["stop_k"]), r["decode"]): r for r in csv.DictReader(f)}
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for k, d, sha, m, c, n, t in rows:
            w.writerow([run, k, d, sha, m, c, n] + [x for term in ("short", "medium", "long") for x in t.get(term, ("", ""))[:2]])
    print(f"{out_csv}: {len(rows)} rows")
    print(f"{'stop':>5} {'label':>9} {'GM-MASE new':>12} {'[S64]':>7} {'diff':>8} {'GM-CRPS new':>12} {'[S64]':>7} {'diff':>8}")
    for k, d, sha, m, c, n, t in rows:
        r = s64.get((k, d))
        bm, bc = (float(r["gm_mase"]), float(r["gm_crps"])) if r else (float("nan"), float("nan"))
        print(f"{k:>4}k {d:>9} {m:12.4f} {bm:7.4f} {m - bm:+8.4f} {c:12.4f} {bc:7.4f} {c - bc:+8.4f}  ({n} configs)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
