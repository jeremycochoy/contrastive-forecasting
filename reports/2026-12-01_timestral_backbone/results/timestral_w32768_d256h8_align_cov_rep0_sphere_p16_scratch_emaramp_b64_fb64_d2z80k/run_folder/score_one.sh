#!/bin/bash
# cf#513, 2026-12-16 (cf-513am, 4 GPUs): one score of the run of this folder on one GPU, for the dispatcher jobs_am.sh of
# elisa (score_loop_gpu.sh for one score). It reads run.env and score.env (SCORE_CODE, DECODES, CONTEXTS), the save and
# the head of heads/<k>k.done, and runs, from eval/<k>k/<label>_<sha8 of SCORE_CODE>/:
#   python3 score.py --backbone <save> --head <head final> [--context <n>] --out <that folder>/gift_eval_results
# The label is <name> for the context full (the window of the backbone), and <name>_c<n> for --context <n> (from 20:20 UTC
# the name ts: the Timestral decode, the default of score.py of 8090b8a0; DECODES of score.env names the decode, and
# DECODE_FLAG=1 adds --decode <DECODES>; a label that starts with "ours" gives --decode ours: the old decode, the order of the
# orchestrator of about 22:00 UTC). 3 tries (a later try adds --resume). The result goes to results/score_<save>_<label>_<sha8>.txt and to logs/score_loop.log. At the end it
# writes eval/<k>k/<label>_<sha8>/end ("ok" or "failed").
#   cd <run folder> && CUDA_VISIBLE_DEVICES=<GPU> CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_one.sh <k> <label> >> logs/score_loop.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
K="${1:?}"; LABEL="${2:?}"
source "$R/run.env"
source "$R/score.env"
log() { echo "$(date -u +%FT%TZ) score (GPU ${CUDA_VISIBLE_DEVICES:-?}): $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
[ -s "$R/heads/${K}k.done" ] || { log "${K}k $LABEL: no heads/${K}k.done"; exit 2; }
save=$(sed -n 's/^save //p' "$R/heads/${K}k.done"); head=$(sed -n 's/^head //p' "$R/heads/${K}k.done")
case $LABEL in *_c[0-9]*) c=${LABEL##*_c};; *) c=full;; esac
case $LABEL in ours*) DEC=ours;; *) DEC=$DECODES;; esac
out="$R/eval/${K}k/${LABEL}_$SHA"
mkdir -p "$out" "$R/results"; rm -f "$out/end"
for t in 1 2 3; do
  [ -s "$out/gift_eval_results/summary.txt" ] && break
  echo "$t" > "$out/tries"
  flags=""; [ "${DECODE_FLAG:-0}" = 1 ] && flags="--decode $DEC"; [ "$c" = full ] || flags="$flags --context $c"
  [ "$t" -gt 1 ] && flags="$flags --resume"
  log "${K}k $LABEL $SHA: try $t: score.py --backbone $save --head $head $flags --out $out/gift_eval_results"
  (cd "$out" && OMP_NUM_THREADS=$SCORE_THREADS MKL_NUM_THREADS=$SCORE_THREADS OPENBLAS_NUM_THREADS=$SCORE_THREADS \
    GIFT_EVAL=$GIFT_EVAL python3 "$SCORE_CODE/score.py" --backbone "$save" --head "$head" $flags \
    --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
  log "${K}k $LABEL $SHA: try $t: exit code $?"
done
if [ -s "$out/gift_eval_results/summary.txt" ]; then
  name=$(basename "$save" .pth)
  { echo "backbone $save"; echo "head $head"; echo "score code $SCORE_CODE, decode $DEC, context $c"; grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } \
    > "$R/results/score_${name}_${LABEL}_$SHA.tmp" && mv "$R/results/score_${name}_${LABEL}_$SHA.tmp" "$R/results/score_${name}_${LABEL}_$SHA.txt"
  log "STOP ${K}k $LABEL $SHA: $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
  echo ok > "$out/end"
else
  log "${K}k $LABEL $SHA: SCORE FAILED after 3 tries"
  echo failed > "$out/end"
fi
