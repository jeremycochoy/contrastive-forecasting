#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): stop_commit_as.sh of box_as for cf-513av: the records of one stop on the branch. In order:
# record_av.sh <which> <k> <sha8>, a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024),
# commit_av.sh. It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_av.sh <f|frep|bn|gru|drop|c0s2|c0s3|l9> <k> <sha8 of the score code> [<box of the head: cf-513av>]
set -euo pipefail
WHICH=${1:?}; K=${2:?}; SHA=${3:?}; LAB=${4:-cf-513av}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av
case $WHICH in
  f) RUN=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[F] ([E] at width 512, muP based on [E])" ;;
  frep) RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[F+Lrep] ([E+Lrep] at width 512, muP based on [E])" ;;
  bn) RUN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[BN] (blue with the sphere and no representation pair)" ;;
  gru) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru; NAME="row 6 (_ab06_gru, [E+Lrep] with the GRU patch embedding)" ;;
  drop) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01; NAME="row 10 (_ab10_dropout01, [E+Lrep] with dropout 0.1)" ;;
  c0s2) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2; NAME="[C0 seed 2] (blue with the sphere, seed 2)" ;;
  c0s3) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3; NAME="[C0 seed 3] (blue with the sphere, seed 3)" ;;
  l9) RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k; NAME="[L9] ([E+Lrep] with 9 + 9 layers, muP based on [E], D2Z to 130k)" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
bash "$W/record_av.sh" "$WHICH" "$K" "$SHA" "$LAB"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "$LAB: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on $LAB (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with $(case $WHICH in f) echo '[E] and the 2 Timestral runs of width 256';; frep) echo '[E+Lrep] and the 2 Timestral runs of width 256';; bn) echo 'blue with the sphere and the 2 Timestral runs of width 256';; gru|drop|l9) echo '[E+Lrep]';; c0s2) echo 'blue with the sphere (seed 1)';; esac) (#513)" > "$msg"
bash "$W/commit_av.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
