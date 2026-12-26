#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): record_as.sh of box_as for [F] and [F+Lrep] on cf-513av. The records of one stop in
# the repository (the worktree wt_box_av), after the end of its puller (pull_head_v4.sh: the head final and its optimizer file in
# S3, the 3 scores on elisa with 97 rows):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (av_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks, the save
#      scale check) and the puller logs to results/<run>/logs_cf-513av_<k>k/.
#   bash record_av.sh <f|frep|bn|gru|drop|c0s2|c0s3|l9> <k> <sha8 of the score code> [<box of the head: cf-513av>]
# 2026-12-23: the rows of the other boxes (gru, drop, c0s2, l9), with the box of the head and the scores as the 4th argument.
set -euo pipefail
WHICH=$1; K=$2; SHA=$3; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; LABELS="ts ts_c8192 ts_c1024"; LAB=${4:-cf-513av}
case $WHICH in
  f) RUN=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  frep) RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  bn) RUN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  gru) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru ;;
  drop) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01 ;;
  c0s2) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2 ;;
  c0s3) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3 ;;
  l9) RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
E=$CF/runner/wt_box_av/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/av_stop_table.py" "$WHICH" "$K" "$SHA" --box "$LAB" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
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
cp -p "$W"/logs/save_scale_check_${RUN}_${K}k_*.txt "$D/" 2> /dev/null || true
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv") rows of ${K}k"
