#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): record_rep1c.sh of w32k_c_rep1c for a small run (TAG S64 or S128). The records
# of one stop in the repository, after its 3 scores (EVENT STOP <k>k COMPLETE of elisa_jobs.sh):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (small_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the logs of the stop (the head log, its memory log, the sampler files, elisa_jobs.log, score_loop.log) to
#      results/<run>/logs_elisa_<k>k/.
#   bash record_small.sh <TAG> <k>
set -euo pipefail
TAG=$1; K=$2; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
LABELS="ts ts_c8192 ts_c1024"; SHA=e2c14843
E=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/small_stop_table.py" "$TAG" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$D/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$D"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
LD=$R/logs_elisa_${K}k; mkdir -p "$LD"
for f in "head_${K}k.log" "head${K}_rows.tsv" "head_${K}k_mem.tsv" elisa_jobs.log score_loop.log; do
  if [ -e "$D/logs/$f" ]; then cp -p "$D/logs/$f" "$LD/"; fi
done
if [ -e "$D/logs/head${K}_gpu.csv" ]; then gzip -c "$D/logs/head${K}_gpu.csv" > "$LD/head${K}_gpu.csv.gz"; fi
echo "$RUN ${K}k: $(ls "$LD" | wc -l) log files in logs_elisa_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv") rows of ${K}k"
