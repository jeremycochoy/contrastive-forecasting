#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): record_at.sh of box_at for the stops of [S64] and [S128] on cf-513au. The records of one
# stop in the repository (the worktree wt_box_au), after the end of its puller (pull_head_v4.sh: the head final and its optimizer file
# in S3, the 3 scores on elisa with 97 rows):
#   1. the stop record results/<run>/stop_<k>k.md and the scores.csv of the run (au_stop_table.py: the run against run C and the other
#      small run at the same step);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks), the puller
#      logs and the check before the first head of the run to results/<run>/logs_cf-513au_<k>k/.
#   bash record_au.sh <s64|s128> <k>
set -euo pipefail
WHICH=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; LABELS="ts ts_c8192 ts_c1024"; LAB=cf-513au; SHA=f2c21236
case $WHICH in
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
L=$CF/$RUN/logs_box_${LAB}_${K}k
try=$(grep -E "${K}k: try [0-9]: train_head.py" "$L/follow_heads.log" | tail -n 1)
[ -n "$try" ] || { echo "no try line of ${K}k in $L/follow_heads.log"; exit 2; }
case $try in *"--data-root /workspace/gift"*) DATA=local ;; *) echo "the head of ${K}k did not read the local copy: $try"; exit 2 ;; esac
E=$CF/runner/wt_box_au/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/au_stop_table.py" "$WHICH" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
D=$R/logs_${LAB}_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" follow_heads.log score_loop.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
[ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
cp -p "$W"/logs/pull_head_${RUN}_${K}k.log "$W"/logs/pull_head_${RUN}_${K}k_head.log "$D/" 2> /dev/null || true
cp -p "$W/logs/first_head_check_$RUN.log" "$D/" 2> /dev/null || true
echo "$RUN ${K}k (head data $DATA): stop_${K}k.md, scores.csv; $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k"
