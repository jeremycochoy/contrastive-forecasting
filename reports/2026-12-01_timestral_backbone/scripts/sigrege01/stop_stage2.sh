#!/bin/bash
# The record of a stop K of the second stage after its head and its 2 scores on a head box: collect.sh of the run (the
# box logs of the head go to logs_<label>_<K>k/), then stop_<K>k.md (stage2_stop_table.py: our 2 scores, the 3 terms,
# Timestral arm 3 at the same step, the curves). RUN: the run (default: the run with L_rep). LABEL: the box of the head
# (default cf-513t). VS: a run of the second stage for a second table at the same stop (the run with no L_rep: VS is the
# run with L_rep).
#   [RUN=<run>] [LABEL=<label>] [VS=<run>] bash stop_stage2.sh <K>
set -uo pipefail
K="${1:?}"; RUN="${RUN:-timestral_w8192_align_rep1c_cov_d2z80k}"; LABEL="${LABEL:-cf-513t}"; VS="${VS:-}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone; D=$EXP/results/$RUN
for c in b4 b4_c1024; do
  [ -s "$CF/$RUN/eval/${K}k/${c}_fa01ce5e/gift_eval_results/summary.txt" ] || { echo "ABORT: no $c score of ${K}k on elisa"; exit 2; }
done
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 1
L=$CF/$RUN/logs_box_${LABEL}_${K}k; if [ -d "$L" ]; then mkdir -p "$D/logs_${LABEL}_${K}k" && cp -p "$L"/*.log "$D/logs_${LABEL}_${K}k/"; fi
python3 "$EXP/scripts/sigrege01/stage2_stop_table.py" "$K" --run "$RUN" ${VS:+--vs "$VS"} > "$D/stop_${K}k.md"
cat "$D/stop_${K}k.md"
echo "S3 record of ${K}k:"; grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$CF/$RUN/s3_box_record.tsv"
git -C "$W" status --short | head -n 30
