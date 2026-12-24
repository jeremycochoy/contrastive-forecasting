#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): record_fb32.sh of w32k_fb32 for the 3 runs of cf-513ar. The records of one stop in the
# repository (the worktree wt_box_ar), after the end of its puller (pull_head_v4.sh: the head final and its optimizer file in S3,
# the 3 scores on elisa with 97 rows):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (ar_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks) and
#      the puller logs to results/<run>/logs_cf-513ar_<k>k/.
#   bash record_ar.sh <rep1c|blue|orange|blue_sphere|orange_sphere> <k>   (the sphere runs: score code f2c21236)
set -euo pipefail
WHICH=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; LABELS="ts ts_c8192 ts_c1024"; SHA=e2c14843; LAB=cf-513ar
case $WHICH in
  rep1c) RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  blue) RUN=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  orange) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  blue_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  orange_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  e) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  el) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=f2c21236 ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
E=$CF/runner/wt_box_ar/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
# The runs of the other boxes (the shared head queue, 20:1x UTC): stop_<k>k.md only, no scores.csv (its owner keeps it: no two
# writers of one file).
case $WHICH in e|el|s64|s128) CSV=() ;; *) CSV=(--csv "$R/scores.csv") ;; esac
python3 "$W/ar_stop_table.py" "$WHICH" "$K" --md "$R/stop_${K}k.md" "${CSV[@]}" > /dev/null
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
L=$CF/$RUN/logs_box_${LAB}_${K}k; D=$R/logs_${LAB}_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" follow_heads.log score_loop.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
[ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
cp -p "$W"/logs/pull_head_${RUN}_${K}k.log "$W"/logs/pull_head_${RUN}_${K}k_head.log "$D/" 2> /dev/null || true
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv" 2> /dev/null || echo 0) rows of ${K}k"
