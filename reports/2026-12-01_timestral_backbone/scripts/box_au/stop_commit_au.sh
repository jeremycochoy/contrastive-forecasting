#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): stop_commit_at.sh of box_at for [S64] and [S128] on cf-513au: the records of one stop on
# the branch. In order: record_au.sh <which> <k>, the score folders to S3 (eval_to_s3_au.py), a commit message with the 3 scores
# (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024), commit_au.sh. It prints the line of the 3 scores (for the PR comment and
# the messages).
#   bash stop_commit_au.sh <s64|s128> <k>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; PY=/home/jupyter/rnd/.venv/bin/python3; SHA=f2c21236
case $WHICH in
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S64] (width 64, 3 + 3 layers, the sphere)"; OTHER="[S128]" ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S128] (width 128, 3 + 3 layers, the sphere)"; OTHER="[S64]" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
out=$(bash "$W/record_au.sh" "$WHICH" "$K"); echo "$out"
"$PY" "$W/eval_to_s3_au.py" "$RUN" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
msg=$(mktemp)
printf '%s\n\n%s\n' "cf-513au: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513au (train_head.py of $SHA, D2Z 15k, the local copy), the scores with the Timestral decode (score.py of $SHA). stop_${K}k.md compares it with run C and $OTHER at ${K}k (#513)" \
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" > "$msg"
bash "$W/commit_au.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
