#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md): stop_commit_av.sh of box_av for cf-513aw: the records of one stop on the branch.
# In order: record_aw.sh <which> <k> <sha8>, a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024),
# commit_aw.sh. It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_aw.sh <sc64|sc128b> <k> <sha8 of the score code>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; SHA=${3:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_aw
case $WHICH in
  sc64) RUN=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[SC64] (blue with the sphere at width 64, 4 heads of 16, 3 + 3 layers)"; REFS="[S64] (the same size, L_align) and blue with the sphere (width 256)" ;;
  sc128b) RUN=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[SC128b] (blue with the sphere at width 128, 4 heads of 32, 3 + 3 layers)"; REFS="[S128] (width 128, 3 + 3 layers, L_align, but 8 heads of 16) and blue with the sphere (width 256)" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
bash "$W/record_aw.sh" "$WHICH" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513aw: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513aw (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with $REFS (#513)" > "$msg"
bash "$W/commit_aw.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
