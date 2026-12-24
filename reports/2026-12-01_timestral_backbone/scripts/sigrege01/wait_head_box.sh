#!/bin/bash
# The waiter of the runner for one stop on a head box of cf#513 (pull_head_box.sh). It ends (so the runner wakes up) at:
#   - DONE <k>k: the puller ended (the head final in S3, the 2 scores on elisa);
#   - ANOMALY: no new poll of the puller for 15 min, a FAILED line, or no python job on the box for 3 polls;
#   - HEARTBEAT: MAX_MIN minutes with no other end.
# FAILED_BASE: the count of FAILED lines in the logs before this waiter (an old try); only more FAILED lines are an anomaly.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> LOG=<log of pull_head_box.sh> [BOX_H=<folder>] [FAILED_BASE=0] bash wait_head_box.sh <k>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; LOG="${LOG:?}"; MAX_MIN="${MAX_MIN:-60}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
H="${BOX_H:-/workspace/cf513}"; end=$(( $(date +%s) + MAX_MIN * 60 )); idle=0
while :; do
  now=$(date -u +%FT%TZ); last=$(grep ' poll: ' "$LOG" | tail -n 1)
  grep -q 'end: the stop is complete' "$LOG" && { echo "$now DONE ${K}k: $last"; exit 0; }
  box=$(timeout 60 ssh -n -p "$PORT" $O "$BOX" "cd $H/$RUN; echo \"jobs \$(pgrep -c -f 'python3 .*/([t]rain_head|[s]core)[.]py ') failed \$(cat logs/follow_heads.log logs/score_loop.log | grep -c FAILED) gpu \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')\"" 2> /dev/null)
  read -r _ jobs _ failed _ <<< "$box"
  [ "${failed:-0}" -gt "${FAILED_BASE:-0}" ] && { echo "$now ANOMALY: a FAILED line on $LABEL; $box; $last"; exit 0; }
  if [ "${jobs:-0}" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  [ "$idle" -ge 4 ] && { echo "$now ANOMALY: no job on $LABEL for $idle polls ('$box'); $last"; exit 0; }
  t=$(date -d "$(cut -c1-20 <<< "$last")" +%s 2> /dev/null || echo 0)
  [ -n "$last" ] && [ $(( $(date +%s) - t )) -gt 900 ] && { echo "$now ANOMALY: the last poll of the head box puller is old: $last"; exit 0; }
  [ "$(date +%s)" -lt "$end" ] || { echo "$now HEARTBEAT: $box; $last"; exit 0; }
  sleep 120
done
