#!/bin/bash
# The record of a stop K of the second stage after its head and its 2 scores on cf-513t: collect.sh of the run (the head
# box logs go to logs_cf-513t_<K>k/), then stop_<K>k.md (stage2_stop_table.py: our 2 scores, the 3 terms, Timestral
# arm 3 at the same step, the curves).
#   bash stop_stage2.sh <K>
set -uo pipefail
K="${1:?}"; RUN=timestral_w8192_align_rep1c_cov_d2z80k
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/wt_sigrege01; EXP=$W/reports/2026-12-01_timestral_backbone; D=$EXP/results/$RUN
for c in b4 b4_c1024; do
  [ -s "$CF/$RUN/eval/${K}k/${c}_fa01ce5e/gift_eval_results/summary.txt" ] || { echo "ABORT: no $c score of ${K}k on elisa"; exit 2; }
done
(cd "$EXP" && bash scripts/sigrege01/collect.sh "$RUN") | tail -n 1
L=$CF/$RUN/logs_box_cf-513t_${K}k; if [ -d "$L" ]; then mkdir -p "$D/logs_cf-513t_${K}k" && cp -p "$L"/*.log "$D/logs_cf-513t_${K}k/"; fi
python3 "$EXP/scripts/sigrege01/stage2_stop_table.py" "$K" > "$D/stop_${K}k.md"
cat "$D/stop_${K}k.md"
echo "S3 record of ${K}k:"; grep -E "/(${RUN}(_r[0-9]+)?_${K}k(_optimizer)?\.pth|${RUN}(_r[0-9]+)?_${K}k_resblock(_r[0-9]+)?_final\.pth)$" "$CF/$RUN/s3_box_record.tsv"
git -C "$W" status --short | head -n 30
