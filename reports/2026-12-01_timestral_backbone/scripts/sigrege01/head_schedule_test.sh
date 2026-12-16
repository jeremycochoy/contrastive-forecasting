#!/bin/bash
# The test of the head schedule of cf#513 on the 10k save of timestral_w8192_align_cov_rep0_d2z80k (the user, 2026-12-14
# 19:20:40 UTC: "You want to make a test with a d2z head and see if it's as good. And also a 15 steps d2z head too. ...
# So that's 2 variation of a classic head you can do at 1 checkpoint."). On the box, in the run folder, after the pair
# of 10k is in checkpoints/ (md5 = its S3 ETag). Code ba9779ad (train_head.py --schedule; no other change of the head).
# The usual flags of a head of the second stage (--covariates, the local copy) and:
#   1. d2z15k: --schedule linear --steps 15000, then its 2 scores (the full context and --context 1024) beside 2.;
#   2. d2z30k: --schedule linear (30,000 steps), then its 2 scores.
# Each head has its own run name and folder (heads_<name>/), each score its own folder (eval_<name>/10k/<label>_fa01ce5e/),
# so no file of a classic head is touched. Up to 3 tries of each head (a new start) and of each score (--resume).
#   cd <run folder> && setsid -f nohup bash head_schedule_test.sh >> logs/head_schedule_test.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"; source "$R/score.env"
CODE_T=/workspace/cf513/code_ba9779ad; SHA=fa01ce5e
SAVE=$R/checkpoints/${RUN}_10k.pth
log() { echo "$(date -u +%FT%TZ) test: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
[ -s "$SAVE" ] && [ -s "${SAVE%.pth}_optimizer.pth" ] || { log "ABORT: no pair of 10k in checkpoints/"; exit 2; }
head_of() {  # name, then the extra flags: train the head, print its final file
  local name=$1 t final; shift
  final=$R/heads_$name/checkpoints/${RUN}_10k_resblock_${name}_final.pth
  mkdir -p "$R/heads_$name"
  for t in 1 2 3; do
    [ -s "$final" ] && break
    log "$name: try $t: train_head.py --backbone $SAVE --head resblock ${HEAD_FLAGS:-} $* --run-name ${RUN}_10k_resblock_$name"
    (cd "$R/heads_$name" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
      python3 "$CODE_T/train_head.py" --backbone "$SAVE" --head resblock ${HEAD_FLAGS:-} "$@" --run-name "${RUN}_10k_resblock_$name" \
      >> "$R/logs/head_10k_$name.log" 2>&1)
    log "$name: try $t: exit code $?"
  done
  [ -s "$final" ] || { log "$name: HEAD FAILED after 3 tries"; return 1; }
  log "$name: head done: $final"
}
scores_of() {  # name: the 2 scores of its head
  local name=$1 c label out t flags final
  final=$R/heads_$name/checkpoints/${RUN}_10k_resblock_${name}_final.pth
  for c in full 1024; do
    label=b4; [ "$c" = full ] || label=b4_c$c
    out=$R/eval_$name/10k/${label}_$SHA; mkdir -p "$out"
    for t in 1 2 3; do
      [ -s "$out/gift_eval_results/summary.txt" ] && break
      flags=""; [ "$c" = full ] || flags="--context $c"; [ "$t" -gt 1 ] && flags="$flags --resume"
      log "$name $label: try $t: score.py --backbone $SAVE --head $final $flags"
      (cd "$out" && OMP_NUM_THREADS=$SCORE_THREADS MKL_NUM_THREADS=$SCORE_THREADS OPENBLAS_NUM_THREADS=$SCORE_THREADS \
        GIFT_EVAL=$GIFT_EVAL python3 "$SCORE_CODE/score.py" --backbone "$SAVE" --head "$final" $flags \
        --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
    done
    if [ -s "$out/gift_eval_results/summary.txt" ]; then
      { echo "backbone $SAVE"; echo "head $final"; echo "score code $SCORE_CODE, decode b4, context $c"
        grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } > "$R/results/score_${RUN}_10k_${name}_${label}_$SHA.txt"
      log "SCORE $name $label: $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
    else
      log "$name $label: SCORE FAILED after 3 tries"
    fi
  done
}
mkdir -p "$R/logs" "$R/results"
log "start: $RUN 10k, code $CODE_T, flags ${HEAD_FLAGS:-}"
head_of d2z15k --schedule linear --steps 15000 && { scores_of d2z15k & }
head_of d2z30k --schedule linear && scores_of d2z30k
wait
log "end"
