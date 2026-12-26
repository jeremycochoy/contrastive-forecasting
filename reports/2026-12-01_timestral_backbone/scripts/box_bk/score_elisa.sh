#!/bin/bash
# cf#513, 2026-12-25 (Plan B of the orchestrator, about 18:00 UTC: the credit ends before the 130k scores of cf-513bm): score_one.sh for elisa.
# One score of [L9-Fixed] on one GPU of elisa (RTX 4090), with score.py of the snapshot $CF/code_756450d0, the Timestral decode, the
# GIFT-Eval data of elisa (/home/jupyter/workspaces/gift-eval-data) and the Python of elisa (/usr/bin/python3). 3 tries (a later try adds
# --resume). nvidia-smi samples the GPU (the peak). The results: $ES/eval/<k>k/<label>_756450d0/ and $ES/results/score_<save>_<label>_756450d0.txt
# (the format of score_one.sh). The label: ts (the context full, 32,768), ts_c<n> (--context <n>).
#   bash score_elisa.sh <k> <label> <backbone .pth> <head final .pth> <GPU> >> $ES/logs/score_elisa.log 2>&1
set -uo pipefail
K=${1:?}; LABEL=${2:?}; SAVE=${3:?}; HEAD=${4:?}; G=${5:?}
CF=/home/jupyter/cf_runs/cf-513; RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
ES=$CF/$RUN/elisa_scores; SC=$CF/code_756450d0; SHA=756450d0; GE=/home/jupyter/workspaces/gift-eval-data
log() { echo "$(date -u +%FT%TZ) score_elisa (GPU $G): $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
case $LABEL in *_c[0-9]*) c=${LABEL##*_c};; *) c=full;; esac
out=$ES/eval/${K}k/${LABEL}_$SHA; mkdir -p "$out" "$ES/results" "$ES/logs"; rm -f "$out/end"
nohup setsid nvidia-smi -i "$G" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
  > "$ES/logs/score${K}_${LABEL}_gpu.csv" 2>&1 < /dev/null &
smi=$!
for t in 1 2 3; do
  [ -s "$out/gift_eval_results/summary.txt" ] && break
  echo "$t" > "$out/tries"
  flags="--decode timestral"; [ "$c" = full ] || flags="$flags --context $c"; [ "$t" -gt 1 ] && flags="$flags --resume"
  log "${K}k $LABEL $SHA: try $t: score.py --backbone $SAVE --head $HEAD $flags --out $out/gift_eval_results"
  (cd "$out" && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    GIFT_EVAL=$GE /usr/bin/python3 "$SC/score.py" --backbone "$SAVE" --head "$HEAD" $flags --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
  log "${K}k $LABEL $SHA: try $t: exit code $?"
done
kill "$smi" 2> /dev/null
peak=$(awk -F', ' '$3 ~ /^[0-9]+$/ {if ($3 + 0 > m) m = $3 + 0} END {print m + 0}' "$ES/logs/score${K}_${LABEL}_gpu.csv")
if [ -s "$out/gift_eval_results/summary.txt" ]; then
  name=$(basename "$SAVE" .pth)
  { echo "backbone $SAVE"; echo "head $HEAD"; echo "score code $SC (elisa, RTX 4090), decode timestral, context $c"; grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } \
    > "$ES/results/score_${name}_${LABEL}_$SHA.tmp" && mv "$ES/results/score_${name}_${LABEL}_$SHA.tmp" "$ES/results/score_${name}_${LABEL}_$SHA.txt"
  log "SCORE END ${K}k $LABEL: ok (peak GPU memory $peak MiB): $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
  echo ok > "$out/end"
else
  log "SCORE END ${K}k $LABEL: failed after 3 tries (peak GPU memory $peak MiB)"
  echo failed > "$out/end"
fi
