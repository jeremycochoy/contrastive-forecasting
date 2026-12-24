#!/bin/bash
# cf#513, 2026-12-20 (run_w32k_c_rep1c_elisa_brief.md): record_fb32.sh of w32k_fb32 for the elisa run. The records of one stop
# in the repository, after its 3 scores (EVENT STOP <k>k COMPLETE of elisa_jobs.sh):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (rep1c_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the logs of the stop (the head log, the 2 sampler files, elisa_jobs.log, score_loop.log) to results/<run>/logs_elisa_<k>k/.
#   bash record_rep1c.sh <k>
set -euo pipefail
K=$1; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_c_rep1c; LABELS="ts ts_c8192 ts_c1024"; SHA=e2c14843
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k; S=$CF/elisa_train/$RUN
E=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/rep1c_stop_table.py" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$S/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$S"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
D=$R/logs_elisa_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" elisa_jobs.log score_loop.log; do [ -e "$S/logs/$f" ] && cp -p "$S/logs/$f" "$D/"; done
[ -e "$S/logs/head${K}_gpu.csv" ] && gzip -c "$S/logs/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_elisa_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv") rows of ${K}k"
