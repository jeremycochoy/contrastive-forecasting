#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): the records of one stop of cf-513ar on the branch. In order: record_ar.sh <which> <k>,
# a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024), commit_ar.sh. It prints the
# line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_ar.sh <rep1c|blue|orange|blue_sphere|orange_sphere> <k>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; SHA=e2c14843
case $WHICH in
  rep1c) RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="run C with L_rep 1" ;;
  blue) RUN=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="run C with the loss of blue" ;;
  orange) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="run C with the loss of orange" ;;
  blue_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="blue with the latent sphere"; SHA=f2c21236 ;;
  orange_sphere) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="orange with the latent sphere"; SHA=f2c21236 ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="S64 with the latent sphere"; SHA=f2c21236 ;;
  e) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="E (run C with the latent sphere)"; SHA=f2c21236 ;;
  el) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="E+Lrep (run C with L_rep 1 and the latent sphere)"; SHA=f2c21236 ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="S128 with the latent sphere"; SHA=f2c21236 ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
bash "$W/record_ar.sh" "$WHICH" "$K"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513ar: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513ar (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with the references of the brief (#513)" > "$msg"
bash "$W/commit_ar.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
