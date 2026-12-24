#!/bin/bash
# cf#513, 2026-12-21 (head_claims/README.md, rule 6): stop_commit_at.sh of box_at for the stops of the other boxes that cf-513au scores
# (record_other_au.sh, eval_to_s3_au.py, commit_au.sh). The text of stop_commit_at.sh: stop_commit_as.sh of box_as for the head box cf-513at: the records of one stop on the
# branch. In order: record_at.sh <which> <k>, the score folders to S3 (eval_to_s3_at.py), a commit message with the 3 scores
# (GM-MASE / GM-CRPS at the contexts 32,768, 8,192 and 1,024), commit_at.sh. It prints the line of the 3 scores (for the PR comment
# and the messages).
#   bash stop_commit_other_au.sh <rep|e|el|s64|s128|blue|orange> <k>
set -euo pipefail
WHICH=${1:?}; K=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; PY=/home/jupyter/rnd/.venv/bin/python3; SHA=f2c21236
case $WHICH in
  rep) RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[C] + L_rep (no sphere)"; SHA=e2c14843
       REFS="run C, R32" ;;
  e) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[E] ([C] + the latent sphere)"; REFS="[C]" ;;
  el) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[E+Lrep] ([C] + L_rep + the latent sphere)"
      REFS="[C] + L_rep" ;;
  s64) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S64] (width 64, 3 + 3 layers, the sphere)"; REFS="run C" ;;
  s128) RUN=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="[S128] (width 128, 3 + 3 layers, the sphere)"; REFS="run C" ;;
  blue) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="blue with the latent sphere"; REFS="run C" ;;
  orange) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; NAME="orange with the latent sphere"; REFS="run C" ;;
  *) echo "unknown run $WHICH"; exit 2 ;;
esac
out=$(bash "$W/record_other_au.sh" "$WHICH" "$K"); echo "$out"
DATA=$(sed -n 's/.*(head data \([a-z]*\)).*/\1/p' <<< "$out")
"$PY" "$W/eval_to_s3_au.py" "$RUN" "$K" "$SHA"
vals=()
for c in ts ts_c8192 ts_c1024; do
  s=$CF/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt
  m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" | awk '{print $NF}'); r=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" | awk '{print $NF}')
  vals+=("$m/$r")
done
line="${vals[0]}, ${vals[1]}, ${vals[2]}"
case $DATA in local) SRC="the local copy" ;; *) SRC="the Hub stream" ;; esac
msg=$(mktemp)
printf '%s\n\n%s\n' "cf-513au: the ${K}k stop of $NAME. GM-MASE/GM-CRPS at the contexts 32,768, 8,192 and 1,024: $line. The head on cf-513au (train_head.py of $SHA, D2Z 15k, $SRC), the scores with the Timestral decode (score.py of $SHA). stop_${K}k.md compares it with $REFS and the 2 Timestral runs (#513)" \
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" > "$msg"
bash "$W/commit_au.sh" "$msg"
rm -f "$msg"
echo "SCORES $WHICH ${K}k (32,768, 8,192, 1,024): $line"
