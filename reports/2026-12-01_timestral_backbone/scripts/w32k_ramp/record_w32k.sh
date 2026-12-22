#!/bin/bash
# cf#513, 2026-12-16: the records of one stop of a run of cf-513am in the repository (record_stop.sh of scratch_b256), after
# the end of its puller (pull_head_v4.sh: the head final and its optimizer file in S3, the scores on elisa with 97 rows):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (w32k_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks) and
#      the puller log to results/<run>/logs_cf-513am_<k>k/.
#   bash record_w32k.sh <rep0|rep1c|l8|l8p16> <k>
set -euo pipefail
T=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_ramp
E=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results
RUN=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['run'])" "$W/w32k_runs.json" "$T")
SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['sha'])" "$W/w32k_runs.json")
case $T in l8|l8p16) LABELS="ts ts_c1024";; *) LABELS="ts ts_c8192 ts_c1024";; esac   # the Timestral decode (score.py 8090b8a0)
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/w32k_stop_table.py" "$T" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
L=$CF/$RUN/logs_box_cf-513am_${K}k; D=$R/logs_cf-513am_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" follow_heads.log score_loop.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
[ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
cp -p "$W"/logs/pull_head_${RUN}_${K}k.log "$D/" 2> /dev/null || true
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_cf-513am_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv") rows of ${K}k"
