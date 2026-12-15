#!/bin/bash
# cf#513, 2026-12-15: the head test on the 80k save of timestral_w8192_align_cov_rep0_d2z80k (the order of the user of
# about 20:55 UTC, through the orchestrator: a D2Z 15k head on the last save of the run most like the new one, to compare
# the 2 head recipes on one graph). It is head_schedule_test.sh for the 80k save and one head. On cf-513v, in the run
# folder, after the 80k pair is in checkpoints/ (each ETag = the S3 object). Code 384eda78 (the head code of the d192h8
# run): train_head.py --head resblock --covariates --schedule linear --steps 15000 (256 rows of 8,192, the default seed),
# the Hub with the token of the box and head_lookahead.py (4 chunks in flight). Then its 2 scores (the full context of
# 8,192 and --context 1024) with score.py of 384eda78. The head has its own run name and folder (heads_d2z15k/), each
# score its own folder (eval_d2z15k/80k/<label>_384eda78/): no file of the classic 80k head is touched. Up to 3 tries of
# the head (a new start) and of each score (--resume). nvidia-smi each second and the rows of the head losses CSV each
# 5 s go to logs/ (head80_sampler.sh).
#   cd <run folder> && setsid -f nohup bash head_test_80k.sh >> logs/head_test_80k.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=timestral_w8192_align_cov_rep0_d2z80k; CODE=/workspace/cf513/code_384eda78; SHA=384eda78; K=80; NAME=d2z15k
SAVE=$R/checkpoints/${RUN}_${K}k.pth; GIFT_EVAL=/workspace/gift-eval-data; HEAD_THREADS=3; SCORE_THREADS=4
FINAL=$R/heads_$NAME/checkpoints/${RUN}_${K}k_resblock_${NAME}_final.pth
CSV=$R/heads_$NAME/checkpoints/${RUN}_${K}k_resblock_${NAME}_losses.csv
log() { echo "$(date -u +%FT%TZ) test: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s /root/.cf513_hf_token ]; then HF_TOKEN=$(cat /root/.cf513_hf_token); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
export HEAD_LOOKAHEAD=4
[ -s "$SAVE" ] && [ -s "${SAVE%.pth}_optimizer.pth" ] || { log "ABORT: no pair of ${K}k in checkpoints/"; exit 2; }
mkdir -p "$R/logs" "$R/results" "$R/heads_$NAME"
log "start: $RUN ${K}k, code $CODE, token $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no), look-ahead $HEAD_LOOKAHEAD"
(setsid -f nohup bash "$R/head80_sampler.sh" "$R" "$CSV" "$FINAL" >> "$R/logs/head80_sampler.log" 2>&1 < /dev/null)
for t in 1 2 3; do
  [ -s "$FINAL" ] && break
  log "$NAME: try $t: train_head.py --backbone $SAVE --head resblock --covariates --schedule linear --steps 15000 --run-name ${RUN}_${K}k_resblock_$NAME"
  (cd "$R/heads_$NAME" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
    python3 "$R/head_lookahead.py" "$CODE/train_head.py" --backbone "$SAVE" --head resblock --covariates --schedule linear \
    --steps 15000 --run-name "${RUN}_${K}k_resblock_$NAME" >> "$R/logs/head_${K}k_$NAME.log" 2>&1)
  log "$NAME: try $t: exit code $?"
done
[ -s "$FINAL" ] || { log "$NAME: HEAD FAILED after 3 tries"; exit 1; }
log "$NAME: head done: $FINAL"
for c in full 1024; do
  label=b4; [ "$c" = full ] || label=b4_c$c
  out=$R/eval_$NAME/${K}k/${label}_$SHA; mkdir -p "$out"
  for t in 1 2 3; do
    [ -s "$out/gift_eval_results/summary.txt" ] && break
    flags=""; [ "$c" = full ] || flags="--context $c"; [ "$t" -gt 1 ] && flags="$flags --resume"
    log "$NAME $label: try $t: score.py --backbone $SAVE --head $FINAL $flags"
    (cd "$out" && OMP_NUM_THREADS=$SCORE_THREADS MKL_NUM_THREADS=$SCORE_THREADS OPENBLAS_NUM_THREADS=$SCORE_THREADS \
      GIFT_EVAL=$GIFT_EVAL python3 "$CODE/score.py" --backbone "$SAVE" --head "$FINAL" $flags \
      --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
  done
  if [ -s "$out/gift_eval_results/summary.txt" ]; then
    { echo "backbone $SAVE"; echo "head $FINAL"; echo "score code $CODE, decode b4, context $c"
      grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } > "$R/results/score_${RUN}_${K}k_${NAME}_${label}_$SHA.txt"
    log "SCORE $NAME $label: $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
  else
    log "$NAME $label: SCORE FAILED after 3 tries"
  fi
done
log "end"
