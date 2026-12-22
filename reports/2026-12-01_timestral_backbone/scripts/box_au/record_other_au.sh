#!/bin/bash
# cf#513, 2026-12-21 (head_claims/README.md, rule 6): record_at.sh of box_at for the stops of the other boxes that cf-513au scores (the label
# cf-513au, the folder box_au, the worktree wt_box_au, au_other_stop_table.py). The text of record_at.sh: record_as.sh of box_as for the stops of the head box cf-513at. The records of one stop
# in the repository (the worktree wt_box_at), after the end of its puller (pull_head_v4.sh: the head final and its optimizer file
# in S3, the 3 scores on elisa with 97 rows):
#   1. the stop table results/<run>/stop_<k>k.md (at_stop_table.py). The runners that own the runs keep scores.csv (cf-513ar and
#      cf-513as, 14:3x UTC): this script does not write it;
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks), the puller
#      logs and the check before the first head of the run to results/<run>/logs_cf-513at_<k>k/.
# The source of the data of the head (the local copy or the Hub stream): the flags of the last try of the stop in follow_heads.log.
#   bash record_other_au.sh <rep|e|el|s64|s128|blue|orange> <k>
set -euo pipefail
WHICH=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; LABELS="ts ts_c8192 ts_c1024"; LAB=cf-513au
SHA=f2c21236
case $WHICH in
  rep) RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k; SHA=e2c14843 ;;
  e) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  el) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  blue) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  orange) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
L=$CF/$RUN/logs_box_${LAB}_${K}k
try=$(grep -E "${K}k: try [0-9]: train_head.py" "$L/follow_heads.log" | tail -n 1)
[ -n "$try" ] || { echo "no try line of ${K}k in $L/follow_heads.log"; exit 2; }
case $try in *"--data-root /workspace/gift"*) DATA=local ;; *) DATA=hub ;; esac
E=$CF/runner/wt_box_au/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/au_other_stop_table.py" "$WHICH" "$K" "$DATA" --md "$R/stop_${K}k.md" > /dev/null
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
echo "$RUN ${K}k (head data $DATA): stop_${K}k.md; $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k"
