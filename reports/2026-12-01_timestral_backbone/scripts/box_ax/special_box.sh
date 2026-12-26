#!/bin/bash
# cf#513, 2026-12-23 (the 2 jobs of the user for the "Forecast heads" appendix of the paper, via the orchestrator, about 00:2x UTC): on
# the box, one new head on the frozen 80k save of [E+Lrep] and its score. train_head.py of f2c21236 with the HEAD_FLAGS of [E+Lrep]
# (--covariates --data-root /workspace/gift --schedule linear) and --head <type> --steps <n>, in its own folder heads_<variant>/ with
# its own run name <run>_80k_<variant> (the head <run>_80k_resblock_final.pth of heads/ stays). Then score.py of f2c21236 at the
# context 32,768 only (--decode timestral, the default mode univariate, 97 configurations, as the 15k head: score_one.sh, label ts),
# 3 tries (a later try adds --resume), and the results file results/score_<run>_80k_<variant>_ts_f2c21236.txt (the text of score_one.sh).
# The end file special_<variant>.end: "ok", "failed head" or "failed score".
#   (on the box) cd <run folder> && setsid -f nohup bash special_box.sh <variant> <head type> <steps> <GPU> >> logs/special_<variant>.log 2>&1 < /dev/null
set -uo pipefail
V=${1:?}; HT=${2:?}; ST=${3:?}; G=${4:?}
RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R=/workspace/cf513/$RUN; CODE=/workspace/cf513/code_f2c21236; SAVE=$R/checkpoints/${RUN}_80k.pth
NAME=${RUN}_80k_$V; D=$R/heads_$V; E=$R/eval_$V/ts_f2c21236; FINAL=$D/checkpoints/${NAME}_final.pth
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID NUMPY_MADVISE_HUGEPAGE=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # the local copy (--data-root): no Hub read
log() { echo "$(date -u +%FT%TZ) special $V: $*"; }
mkdir -p "$D" "$R/logs" "$E" "$R/results"; rm -f "$R/special_$V.end"
[ -s "$SAVE" ] && [ -s "${SAVE%.pth}_optimizer.pth" ] || { log "no save pair $SAVE"; echo "failed head" > "$R/special_$V.end"; exit 2; }
(setsid nohup bash /workspace/cf513/head_sampler.sh "$R" "80_$V" "$D/checkpoints/${NAME}_losses.csv" "$FINAL" "$G" >> "$R/logs/head_sampler_$V.log" 2>&1 < /dev/null &)
log "GPU $G: train_head.py --backbone $SAVE --head $HT --covariates --data-root /workspace/gift --schedule linear --steps $ST --run-name $NAME"
(cd "$D" && OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python3 "$CODE/train_head.py" --backbone "$SAVE" --head "$HT" --covariates \
  --data-root /workspace/gift --schedule linear --steps "$ST" --run-name "$NAME" >> "$R/logs/head_80k_$V.log" 2>&1)
log "train_head.py exit code $?"
[ -s "$FINAL" ] || { log "HEAD FAILED: no $FINAL"; echo "failed head" > "$R/special_$V.end"; exit 2; }
for t in 1 2 3; do
  [ -s "$E/gift_eval_results/summary.txt" ] && break
  echo "$t" > "$E/tries"
  fl="--decode timestral"; [ "$t" -gt 1 ] && fl="$fl --resume"
  log "score try $t: score.py --backbone $SAVE --head $FINAL $fl --out $E/gift_eval_results"
  (cd "$E" && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GIFT_EVAL=/workspace/gift-eval-data python3 "$CODE/score.py" \
    --backbone "$SAVE" --head "$FINAL" $fl --out "$E/gift_eval_results" >> "$E/score.log" 2>&1)
  log "score try $t: exit code $?"
done
[ -s "$E/gift_eval_results/summary.txt" ] || { log "SCORE FAILED after 3 tries"; echo "failed score" > "$R/special_$V.end"; exit 2; }
{ echo "backbone $SAVE"; echo "head $FINAL"; echo "score code $CODE, decode timestral, context full"
  grep -E '^(GM-|short |medium |long )' "$E/gift_eval_results/summary.txt"; } > "$R/results/score_${RUN}_80k_${V}_ts_f2c21236.txt"
log "end: $(grep -E '^GM-' "$E/gift_eval_results/summary.txt" | tr '\n' ' ')"
echo ok > "$R/special_$V.end"
