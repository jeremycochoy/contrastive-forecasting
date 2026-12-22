#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): record_ar.sh of box_ar for the 2 sphere runs of cf-513as. The records of one stop
# in the repository (the worktree wt_box_as), after the end of its puller (pull_head_v4.sh: the head final and its optimizer file
# in S3, the 3 scores on elisa with 97 rows):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (as_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks) and
#      the puller logs to results/<run>/logs_cf-513as_<k>k/.
#   bash record_as.sh <c|rep> <k> <sha8>
set -euo pipefail
WHICH=$1; K=$2; SHA=$3; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; LABELS="ts ts_c8192 ts_c1024"; LAB=cf-513as
case $WHICH in
  c) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  rep) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  blue_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  orange_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
# A run of another box (the shared head queue): stop_<k>k.md, eval/ and logs/ only. Its scores.csv stays with the runner of its box.
case $WHICH in c|rep) CSV=(--csv "$CF/runner/wt_box_as/reports/2026-12-01_timestral_backbone/results/$RUN/scores.csv") ;; *) CSV=() ;; esac
E=$CF/runner/wt_box_as/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/as_stop_table.py" "$WHICH" "$K" "$SHA" --md "$R/stop_${K}k.md" "${CSV[@]}" > /dev/null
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
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k; stop_${K}k.md; scores.csv: $( [ ${#CSV[@]} -gt 0 ] && grep -c ",${K},ts" "$R/scores.csv" || echo "not written (a run of another box)") rows of ${K}k"
