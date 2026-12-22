#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): stop_commit_as.sh of box_as for cf-513av: the records of one stop on the branch. In order:
# record_av.sh <which> <k> <sha8>, a commit message with the 3 scores (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024),
# commit_av.sh. It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_av.sh <f|frep|bn> <k> <sha8 of the score code>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; SHA=${3:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av
case $WHICH in
  f) RUN=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[F] ([E] at width 512, muP based on [E])" ;;
  frep) RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[F+Lrep] ([E+Lrep] at width 512, muP based on [E])" ;;
  bn) RUN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[BN] (blue with the sphere and no representation pair)" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
bash "$W/record_av.sh" "$WHICH" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n' "cf-513av: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513av (train_head.py of $SHA, D2Z 15k), the scores with the Timestral decode. stop_${K}k.md compares it with $(case $WHICH in f) echo '[E]';; frep) echo '[E+Lrep]';; bn) echo 'blue with the sphere';; esac) and the 2 Timestral runs of width 256 (#513)" > "$msg"
bash "$W/commit_av.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
