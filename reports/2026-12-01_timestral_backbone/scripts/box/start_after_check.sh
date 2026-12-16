#!/bin/bash
# Start a run of 4,096 values of cf#513 on the box of a run of today, right after the stop of that run, and only
# after the GPU check (run brief of round 4). This is start_after.sh with 2 more steps between the stop and the start:
#   1. Each 30 s: the file stop of the run folder of AFTER and no trainer of AFTER (as start_after.sh).
#   2. The GPU room: WAIT_S s after the stop (the follower of AFTER starts its last head), then each 30 s, until the
#      GPU has NEED_MIB free and no score.py runs on the box (a score allocates more memory at each configuration).
#      At most ROOM_MIN minutes.
#   3. gpu_check_box.sh on the box with the loss of RUN (one training step and one head step of 256 rows of 4,096
#      values at the same time). Its folder goes to $CF/gpu_check/<run>/.
#   4. "GPU CHECK: PASS": start_run.sh for RUN. Else no start, and exit code 1.
# NEED_MIB: the peaks of round 6 (memory_speed_fused.txt), 18,935 MiB for the run and 9,109 MiB for the head, plus
# 300 MiB for the cross-batch term of the contrastive loss and 556 MiB of margin.
#   AFTER=<run of today> RUN=<new run> LOSS=<align|contrastive> LABEL=<label> ID=<vast id> BOX=root@<ip> \
#     BOX_PORT=<port> setsid -f nohup bash start_after_check.sh >> $CF/logs/start_after_check_<run>.log 2>&1 < /dev/null
set -uo pipefail
AFTER="${AFTER:?}"; RUN="${RUN:?}"; LOSS="${LOSS:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"; BOX="${BOX:?}"; PORT="${BOX_PORT:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
MAX_HOURS="${MAX_HOURS:-8}"; WAIT_S="${WAIT_S:-180}"; ROOM_MIN="${ROOM_MIN:-90}"; NEED_MIB="${NEED_MIB:-28900}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout "${T:-60}" ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_after_check: $*"; }
G=$H/gpu_check
x "[ -s $G/gpu_check_box.sh ] && [ -s $G/smoke_w4096_align_2k.pth ] && [ -s $H/setup_done_$RUN ]" \
  || { log "ABORT: no $G/gpu_check_box.sh, $G/smoke_w4096_align_2k.pth or $H/setup_done_$RUN on the box"; exit 2; }
CODE=$H/$(x "cut -d' ' -f4 $H/setup_done_$RUN")
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
log "$RUN after the stop of $AFTER ($H/$AFTER/stop and no trainer of $AFTER), poll 30 s, at most $MAX_HOURS h; code $CODE"
last="-"
while :; do
  [ "$(date +%s)" -lt "$end" ] || { log "no stop of $AFTER in $MAX_HOURS h: end, no start"; exit 1; }
  [ -e "$CF/logs/stop_start_after_$RUN" ] && { log "stop file on elisa: end, no start"; exit 1; }
  now=$(x "[ -e $H/$AFTER/stop ] && echo stop || echo nostop; pgrep -c -f -- '--run-name $AFTER( |\$)' || true" | paste -sd' ')
  [ "$now" = "$last" ] || log "box: ${now:-no answer}"
  last=$now
  [ "$now" = "stop 0" ] && break
  sleep 30
done
log "$AFTER stopped: wait $WAIT_S s, then GPU room: $NEED_MIB MiB free and no score.py, at most $ROOM_MIN min"
sleep "$WAIT_S"
room_end=$(( $(date +%s) + ROOM_MIN * 60 )); last="-"
while :; do
  [ -e "$CF/logs/stop_start_after_$RUN" ] && { log "stop file on elisa: end, no start"; exit 1; }
  now=$(x "nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | tr -d ' '; pgrep -c -f 'python3 .*/[s]core[.]py ' || true; pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true" | paste -sd' ')
  mem=""; scores=""; heads=""
  read -r mem scores heads <<< "$now"
  tot=${mem%,*}; used=${mem#*,}
  if [[ "$tot" =~ ^[0-9]+$ && "$used" =~ ^[0-9]+$ ]]; then free=$((tot - used)); else free=0; fi
  [ "$now" = "$last" ] || log "box: GPU total,used ${mem:-?} MiB (free $free), score.py $scores, train_head.py $heads"
  last=$now
  [ "$free" -ge "$NEED_MIB" ] && [ "$scores" = 0 ] && break
  [ "$(date +%s)" -lt "$room_end" ] || { log "no GPU room in $ROOM_MIN min: end, no start"; exit 1; }
  sleep 30
done
log "GPU room: gpu_check_box.sh $CODE $LOSS (the head of the smoke save of 4,096 values)"
T=1200 x "cd $G && bash gpu_check_box.sh $CODE $LOSS $G/smoke_w4096_align_2k.pth $G/$RUN" > /dev/null 2>&1
mkdir -p "$CF/gpu_check"
timeout 300 rsync -a --exclude='*.pth' -e "ssh -p $PORT $O" "$BOX:$G/$RUN/" "$CF/gpu_check/$RUN/" < /dev/null \
  || log "copy of $G/$RUN to elisa failed"
verdict=$(tail -n 1 "$CF/gpu_check/$RUN/gpu_check.txt" 2> /dev/null)
grep -E '^(GPU total|training step,|head step,|sum of|total GPU)' "$CF/gpu_check/$RUN/gpu_check.txt" 2> /dev/null \
  | while read -r l; do log "$l"; done
log "${verdict:-no verdict}"
case "$verdict" in
  "GPU CHECK: PASS") ;;
  *) log "no start of $RUN: tell the orchestrator"; exit 1 ;;
esac
log "start_run.sh $RUN"
BOX=$BOX BOX_PORT=$PORT RUN=$RUN LABEL=$LABEL ID=$ID CF=$CF BOX_H=$H bash "$HERE/start_run.sh"
rc=$?
log "start_run.sh exit code $rc"; exit "$rc"
