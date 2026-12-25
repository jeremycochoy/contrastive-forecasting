#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of 20:5x UTC: "the scores go to the queue on cf-513be and on the free GPUs"): a score
# queue runner (score_queue_av.sh) on GPU <g> of box <x> when the dispatcher of that box has no more job for it. The condition:
#   - mode jobs: each head of HEADS has a claim (ablation_claims/ or head_claims/), and GPU <g> has had no compute process for 3
#     checks in a row (60 s apart; the dispatcher picks a job within 60 s);
#   - mode end: the event "JOBS END cf-513<x>" (a box of one GPU whose dispatcher ends).
# Then logs/HOLD_cf-513<x>_gpu<g> (the dispatcher takes no new job on that GPU) and score_queue_av.sh <x> with QGPU=<g>.
#   X=<x> G=<g> MODE=<jobs|end> [HEADS="<run>:<k> ..."] [QSKIP=<regex>] setsid -f nohup bash q_free.sh >> logs/q_free_<x>_<g>.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; X=${X:?}; G=${G:?}; MODE=${MODE:?}; LABEL=cf-513$X
case $X in bg) B=root@72.19.63.172; P=50255;; bj) B=root@76.100.228.184; P=23352;; bi) B=root@174.78.228.101; P=41004;; *) echo "bg, bj or bi"; exit 2;; esac
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-60}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) q_free $X GPU $G: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
claimed() {  # 0 when each head of HEADS has a claim
  local x run k
  for x in ${HEADS:-}; do
    run=${x%:*}; k=${x#*:}
    [ -s "$CF/ablation_claims/${run}_${k}k/owner.txt" ] || [ -s "$CF/head_claims/${run}_${k}k/owner.txt" ] || return 1
  done
  return 0
}
n0=$(wc -l < "$L/events.log")
log "start: mode $MODE, heads ${HEADS:-none}, skip '${QSKIP:-}'"
idle=0
while :; do
  if [ "$MODE" = end ]; then
    tail -n +$((n0 + 1)) "$L/events.log" | grep -q -E "^[^ ]+ JOBS END $LABEL:" && break
  elif claimed; then
    n=$(xa "nvidia-smi --id=$G --query-compute-apps=pid --format=csv,noheader | grep -c ." 2> /dev/null)
    if [ "$n" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
    [ "$idle" -ge 3 ] && break
  fi
  sleep 60
done
touch "$L/HOLD_${LABEL}_gpu$G"
cd "$W" && X=$X QGPU=$G QSKIP=${QSKIP:-} setsid -f nohup bash score_queue_av.sh "$X" >> "$L/score_queue_${X}_gpu$G.log" 2>&1 < /dev/null
ev "QUEUE ON FREE GPU $LABEL GPU $G: score_queue_av.sh $X with QGPU=$G (mode $MODE), logs/HOLD_${LABEL}_gpu$G for the dispatcher"
log "end"
