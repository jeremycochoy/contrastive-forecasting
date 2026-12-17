#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_p16_brief.md, run_w32k_w256_brief.md): record_w32k.sh of w32k_ramp for the runs A and B of
# cf-513an. The records of one stop in the repository, after the end of its puller (pull_head_v4.sh: the head final and its optimizer file in S3, the 3
# scores on elisa with 97 rows):
#   1. the stop table: results/<run>/stop_<k>k.md and the rows of results/<run>/scores.csv (an_stop_table.py);
#   2. the eval folders (summary.txt, all_results.csv, context.txt, score.log, tries) to results/<run>/eval/<k>k/;
#   3. the head losses CSV (gzip) to results/<run>/heads/;
#   4. the box logs of the stop (the head log, the 2 sampler files, follow_heads.log, score_loop.log, the row checks) and
#      the puller logs to results/<run>/logs_<label of the head box>_<k>k/.
#   bash record_an.sh <A|B> <k>
set -euo pipefail
T=$1; K=$2; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; LABELS="ts ts_c8192 ts_c1024"
RUN=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import an_stop_table as A; print(A.RUNS[sys.argv[2]]['run'])" "$W" "$T")
SHA=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import an_stop_table as A; print(A.RUNS[sys.argv[2]]['sha'])" "$W" "$T")
E=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results
R=$E/$RUN; mkdir -p "$R/eval/${K}k" "$R/heads"
python3 "$W/an_stop_table.py" "$T" "$K" --md "$R/stop_${K}k.md" --csv "$R/scores.csv" > /dev/null
for c in $LABELS; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA; d=$R/eval/${K}k/${c}_$SHA; mkdir -p "$d/gift_eval_results"
  cp -p "$s"/gift_eval_results/{summary.txt,all_results.csv,context.txt} "$d/gift_eval_results/"
  cp -p "$s"/score.log "$s"/tries "$d/"
  [ "$(wc -l < "$d/gift_eval_results/all_results.csv")" = 98 ] || { echo "the results file of $c has not 98 lines"; exit 2; }
done
h=$(ls -t "$CF/$RUN"/heads/checkpoints/*_${K}k_resblock*_losses.csv | head -n 1)
gzip -c "$h" > "$R/heads/$(basename "$h").gz"
# The box of the head: the label in its claim (jobs_an.sh v3: cf-513an or the head box cf-513ao).
LAB=$(cut -d' ' -f1 "$W/logs/claims/head_${RUN}_${K}k/box" 2> /dev/null); LAB=${LAB:-cf-513an}
L=$CF/$RUN/logs_box_${LAB}_${K}k; D=$R/logs_${LAB}_${K}k; mkdir -p "$D"
for f in "head_${K}k.log" "head${K}_rows.tsv" follow_heads.log score_loop.log; do [ -e "$L/$f" ] && cp -p "$L/$f" "$D/"; done
[ -e "$L/head${K}_gpu.csv" ] && gzip -c "$L/head${K}_gpu.csv" > "$D/head${K}_gpu.csv.gz"
cp -p "$L"/rows_*.txt "$D/" 2> /dev/null || true
cp -p "$W"/logs/pull_head_${RUN}_${K}k.log "$W"/logs/pull_head_${RUN}_${K}k_head.log "$D/" 2> /dev/null || true
echo "$RUN ${K}k: $(ls "$D" | wc -l) log files in logs_${LAB}_${K}k; stop_${K}k.md; scores.csv: $(grep -c ",${K},ts" "$R/scores.csv") rows of ${K}k"
