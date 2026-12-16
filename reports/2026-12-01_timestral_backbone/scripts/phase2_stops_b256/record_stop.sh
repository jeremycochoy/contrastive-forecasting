#!/bin/bash
# cf#513, 2026-12-16: the records of one stop in the repository, after the end of its puller (pull_head_v3.sh: the head
# final and its optimizer file in S3, the scores on elisa with 97 rows each). Runs: a (phase 2), b (Task B, stopped),
# rep0 and rep1c (the 2 runs with the EMA ramp).
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (stop_table.py or
#      ramp_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks) and
#      the puller log to results/<run>/logs_<box label>_<k>k/.
#   bash record_stop.sh <a|b|rep0|rep1c> <k>
set -euo pipefail
T=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256
E=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results
case $T in
  a) RUN=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; LABELS="b4 b4_c8192 b4_c1024"; TABLE="stop_table.py a" ;;
  b) RUN=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k; LABELS="b4 b4_c8192 b4_c1024"; TABLE="stop_table.py b" ;;
  rep0) RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k; LABELS="b4 b4_c1024"; TABLE="ramp_stop_table.py rep0" ;;
  rep1c) RUN=timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k; LABELS="b4 b4_c1024"; TABLE="ramp_stop_table.py rep1c" ;;
esac
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/${TABLE% *}" "${TABLE#* }" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_3c5e53e4; d=$R/eval/${K}k/${c}_3c5e53e4; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
for L in "$CF/$RUN"/logs_box_cf-513a[jkl]_${K}k; do
  [ -d "$L" ] || continue
  label=${L##*/logs_box_}; label=${label%_${K}k}; D=$R/logs_${label}_${K}k; mkdir -p "$D"
  for f in "head_${K}k.log" "head_${K}k_resume.log" "head${K}_rows.tsv" follow_heads.log score_loop.log p2x_resume.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
  [ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
  cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
  cp -p "$W"/logs/pull_head_${RUN}_${K}k*_${label}.log "$D/" 2> /dev/null || true
  echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_${label}_${K}k"
done
echo "$RUN ${K}k: stop_${K}k.md; scores.csv: $(grep -c ",${K},b4" "$R/scores.csv") rows of ${K}k"
