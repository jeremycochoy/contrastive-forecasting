#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): stop_commit_ar.sh of box_ar for cf-513as: the records of one stop on the branch.
# In order: record_as.sh <which> <k> <sha8>, a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192
# and 1,024), commit_as.sh. It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_as.sh <c|rep> <k> <sha8>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; SHA=${3:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as
case $WHICH in
  c) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[E] ([C] + the latent sphere)" ;;
  rep) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[E+Lrep] ([C] + L_rep + the latent sphere)" ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S64]" ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S128]" ;;
  blue_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="blue + the latent sphere" ;;
  orange_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="orange + the latent sphere" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
bash "$W/record_as.sh" "$WHICH" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513as: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513as (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with its twin with no sphere and the 2 Timestral runs; the shared head queue (#513)" > "$msg"
bash "$W/commit_as.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
