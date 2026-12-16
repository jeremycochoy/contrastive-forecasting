#!/bin/bash
# The score loop of the run of this folder (cf#513). At each pass it reads score.env (SCORE_CODE,
# DECODES, DECODE_FLAG, CONTEXTS), so a new score code needs no new start. For each stop with a head
# (heads/<k>k.done), each decode and each context, with no summary yet, it runs one score, from
# eval/<k>k/<label>_<sha8 of SCORE_CODE>/:
#   python3 score.py --backbone <save> --head <head>_final.pth [--decode <decode>] [--context <n>] --out <that folder>/gift_eval_results
# (--decode only with DECODE_FLAG=1; GIFT_EVAL is the GIFT-Eval data of the box). The label is the decode for the
# context full (the window of the backbone), and <decode>_c<n> for --context <n> (round 4). No CONTEXTS: full. One score at one
# time on the box: a score starts only when 2 counts 90 s apart find no score.py of any run on the box
# (run 2 of cf#513 scores next to the last scores of run 1, whose loop does not count). Then it reads
# score.env again. A score has 3 tries (a later try adds --resume). The result
# goes to results/score_<save>_<label>_<sha8>.txt and to the log. The file score_stop ends the loop.
# score_loop_gpu.sh (cf#513, 2026-12-16): score_loop.sh with one change: one score at one time on the GPU of the loop
# (CUDA_VISIBLE_DEVICES), not on the box, so a box with 2 GPUs runs 2 scores at one time.
#   cd <run folder> && CUDA_VISIBLE_DEVICES=<GPU> setsid -f nohup bash score_loop_gpu.sh >> logs/score_loop.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
log() { echo "$(date -u +%FT%TZ) score: $*"; }
# Round 3 (the user, 2026-12-02): a read token of the Hub on each box, in the file HF_TOKEN_FILE of run.env
# (root only; never in a log). With no file: the anonymous stream.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
next_score() {  # "k decode context label save head out" of the first score to make, or nothing
  local k d c label save head out
  for k in $STOPS; do
    [ -s "$R/heads/${k}k.done" ] || continue
    save=$(sed -n 's/^save //p' "$R/heads/${k}k.done"); head=$(sed -n 's/^head //p' "$R/heads/${k}k.done")
    for d in $DECODES; do
      for c in ${CONTEXTS:-full}; do
        label=$d; [ "$c" = full ] || label="${d}_c$c"
        out="$R/eval/${k}k/${label}_$SHA"
        [ -s "$out/gift_eval_results/summary.txt" ] && continue
        [ "$(cat "$out/tries" 2> /dev/null || echo 0)" -ge 3 ] && continue
        echo "$k $d $c $label $save $head $out"; return
      done
    done
  done
}
box_scores() {  # the count of the scores on the GPU of this loop (CUDA_VISIBLE_DEVICES of each score.py), of all runs
  local n=0 q
  for q in $(pgrep -f 'python3 .*/[s]core[.]py '); do
    [ "$(tr '\0' '\n' < /proc/$q/environ 2> /dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')" = "${CUDA_VISIBLE_DEVICES:-}" ] && n=$((n + 1))
  done
  echo "$n"
}
mkdir -p "$R/eval" "$R/results"
log "start: $RUN, stops $STOPS"
waiting=""
while [ ! -e "$R/score_stop" ]; do
  CONTEXTS=full
  source "$R/score.env"
  SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
  k=""; d=""; c=""; label=""; save=""; head=""; out=""
  read -r k d c label save head out < <(next_score) || true
  if [ -z "${out:-}" ]; then sleep 60; continue; fi
  if [ "$(box_scores)" -gt 0 ] || { sleep 90; [ "$(box_scores)" -gt 0 ]; }; then
    [ "$waiting" = "$out" ] || log "${k}k $label $SHA: a score of another run runs on the box: wait"
    waiting=$out; sleep 60; continue
  fi
  waiting=""
  mkdir -p "$out"
  t=$(( $(cat "$out/tries" 2> /dev/null || echo 0) + 1 )); echo "$t" > "$out/tries"
  flags=""; [ "$DECODE_FLAG" = 1 ] && flags="--decode $d"; [ "$c" = full ] || flags="$flags --context $c"
  [ "$t" -gt 1 ] && flags="$flags --resume"
  log "${k}k $label $SHA: try $t: score.py --backbone $save --head $head $flags --out $out/gift_eval_results"
  (cd "$out" && OMP_NUM_THREADS=$SCORE_THREADS MKL_NUM_THREADS=$SCORE_THREADS OPENBLAS_NUM_THREADS=$SCORE_THREADS \
    GIFT_EVAL=$GIFT_EVAL python3 "$SCORE_CODE/score.py" --backbone "$save" --head "$head" $flags \
    --out "$out/gift_eval_results" >> "$out/score.log" 2>&1)
  rc=$?
  if [ -s "$out/gift_eval_results/summary.txt" ]; then
    name=$(basename "$save" .pth)
    { echo "backbone $save"; echo "head $head"; echo "score code $SCORE_CODE, decode $d, context $c"; grep -E '^(GM-|short |medium |long )' "$out/gift_eval_results/summary.txt"; } \
      > "$R/results/score_${name}_${label}_$SHA.tmp" && mv "$R/results/score_${name}_${label}_$SHA.tmp" "$R/results/score_${name}_${label}_$SHA.txt"
    log "STOP ${k}k $label $SHA: $(grep -E '^GM-' "$out/gift_eval_results/summary.txt" | tr '\n' ' ')"
  else
    log "${k}k $label $SHA: try $t failed (exit code $rc)"
    [ "$t" -ge 3 ] && log "${k}k $label $SHA: SCORE FAILED after 3 tries"
  fi
  k=""; d=""; c=""; label=""; save=""; head=""; out=""
done
log "score_stop file: end"
