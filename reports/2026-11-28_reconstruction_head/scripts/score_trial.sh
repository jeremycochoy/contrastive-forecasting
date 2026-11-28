#!/bin/bash
# Score heads of the trial of #486: strategy B4 on the 97 GIFT-Eval configs, 64
# windows in one pass, on the GPU. This is the protocol of the control head
# (eval_local.sh of #373, device=cuda configs=97 filter= fbs=64).
#
# With no tag it scores each head of the trial, SCORE_JOBS at once. A score
# that stops goes on from the configs that it has. A head with a score is
# skipped. The files of one head:
#   $BASE/heads/<tag>/gift/all_results.csv   the result of each config
#   $BASE/heads/<tag>/gift/shard_0/shard.log the time of each config
#   $BASE/results/score_<tag>.txt            GM-Relative MASE
#
# Usage:     GPU=1 bash score_trial.sh [<tag> ...]
# A dry run: EVAL_DEVICE=cpu EVAL_CONFIG_FILTER='^(hospital|us_births/M)/short$' \
#              EVAL_EXPECT_CONFIGS=2 STEPS=4 BASE=<folder> bash score_trial.sh
# Settings:  trial_env.sh, SCORE_JOBS=2, EVAL_DEVICE=cuda, GIFT_EVAL
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/trial_env.sh"
SCORE_JOBS="${SCORE_JOBS:-2}"
export EVAL_DEVICE="${EVAL_DEVICE:-cuda}" EVAL_FORECAST_BATCH_SIZE=64 EVAL_SHARDS=1 EVAL_STRATEGY=B4
export WT="$CODE" BB_GPU="$GPU" CF_BB_SHAPE="$SHAPE" CF393_EVAL_SLOTS="$SCORE_JOBS" CF393_EVAL_SLOTDIR="$BASE/evalslots"
EVAL_LOCAL="$CODE/reports/2026-08-08_rollout_depth/scripts/eval_local.sh"
PROTOCOL="device=$EVAL_DEVICE configs=${EVAL_EXPECT_CONFIGS:-97} filter=${EVAL_CONFIG_FILTER:-} fbs=64"

score_head(){  # <tag>
  local dir="$HEADS/$1" head="$HEADS/$1/qhead_$1_final.pth"
  [ -s "$head" ] || { log "no final head: $1"; return 1; }
  mkdir -p "$dir/gift" && echo "$PROTOCOL" >"$dir/gift/protocol.txt" || return 1
  bash "$EVAL_LOCAL" "$1" 166 student "$BB" "$head" "$dir" "$RES/score_$1.txt" >>"$LOGS/score_$1.log" 2>&1 </dev/null
}

check_backbone || exit 2
mkdir -p "$RES" "$LOGS" || exit 2
[ "$#" -gt 0 ] || set -- $(trial_tags)
log "score: $# heads, $SCORE_JOBS at once, $PROTOCOL"
fail="$(mktemp)"
for tag in "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge "$SCORE_JOBS" ]; do wait -n; done
  ( start=$SECONDS
    if score_head "$tag"; then log "score $tag: $(cat "$RES/score_$tag.txt") ($(( SECONDS - start )) s)"
    else log "score $tag FAILED: $LOGS/score_$tag.log"; echo "$tag" >>"$fail"; fi ) &
done
wait
rc=0; [ -s "$fail" ] && rc=1
rm -f "$fail"
log "SCORE_END rc=$rc"
exit "$rc"
