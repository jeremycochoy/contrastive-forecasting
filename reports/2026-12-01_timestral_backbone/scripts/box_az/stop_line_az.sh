#!/bin/bash
# cf#513, 2026-12-22 (cf-513az): one line of a recorded stop for the messages and the PR comments: the row, its change, the scores at
# the 3 contexts (GM-MASE/GM-CRPS) and the verdicts against the reference (from stop_<k>k.md of wt_box_az).
#   bash stop_line_az.sh <row or extra id> <k>
ROW=${1:?}; K=${2:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_az; source "$W/lib_az.sh"
RUN=$(run_of "$ROW") || exit 2; M=/home/jupyter/cf_runs/cf-513/runner/wt_box_az/reports/2026-12-01_timestral_backbone/results/$RUN/stop_${K}k.md
[ -s "$M" ] || { echo "no $M"; exit 2; }
ch=$(grep -v '^#' "$W/rows_az.tsv" "$W/extra_heads_az.tsv" 2> /dev/null | awk -F'\t' -v r="$ROW" '{split($0, a, ":"); sub(/^[^:]*:/, "")} $1 == r {print ($3 == "EL" || $3 == "BS") ? $4 : $5}' | head -n 1)
python3 - "$M" "$ROW" "$K" "$ch" <<'PY'
import re, sys
m, row, k, ch = sys.argv[1:]
t = open(m).read()
v = {}
for c, s, me, ref, d, verdict in re.findall(r"^\| ([0-9,]+) \| (GM-MASE|GM-CRPS) \| ([0-9.]+) \| ([0-9.n/a]+) \| ([-+0-9.n/a]+) \| ([a-z ]+) \|", t, re.M):
    v[(c, s)] = (me, d, verdict.strip())
ctx = ["32,768", "8,192", "1,024"]
scores = ", ".join(f"{v[(c, 'GM-MASE')][0]}/{v[(c, 'GM-CRPS')][0]}" for c in ctx if (c, "GM-MASE") in v)
short = {"within noise": "=", "better": "better", "worse": "WORSE"}
verd = "; ".join(f"{c}: MASE {v[(c, 'GM-MASE')][1]} {short.get(v[(c, 'GM-MASE')][2], v[(c, 'GM-MASE')][2])}, CRPS {v[(c, 'GM-CRPS')][1]} "
                 f"{short.get(v[(c, 'GM-CRPS')][2], v[(c, 'GM-CRPS')][2])}" for c in ctx if (c, "GM-MASE") in v)
print(f"row {row} ({ch.replace(' -rep-positive', ', no --rep-positive')}) {k}k: {scores} [{verd}]")
PY
