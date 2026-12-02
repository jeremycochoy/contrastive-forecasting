#!/bin/bash
# Start run 2 of cf#513 on the box of run 1 right after the stop of run 1, not before (brief of the
# runner, round 2). Each 30 s it reads 2 facts of the box: the file stop of the run folder of AFTER
# (stop_at.sh writes it when the backbone and the optimizer file of the STOP_K save both load) and the
# count of the trainers of AFTER. When the file is there and no trainer of AFTER runs, it runs
# start_run.sh for RUN, one time. It ends with no start after MAX_HOURS, or at the file
# $CF/logs/stop_start_after_<run>. It logs each change of the 2 facts ("stop 0" starts the run).
#   AFTER=<run 1> RUN=<run 2> LABEL=<label> ID=<vast id> BOX=root@<ip> BOX_PORT=<port> \
#     setsid -f nohup bash start_after.sh >> $CF/logs/start_after_<run 2>.log 2>&1 < /dev/null
set -uo pipefail
AFTER="${AFTER:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"; BOX="${BOX:?}"; PORT="${BOX_PORT:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
MAX_HOURS="${MAX_HOURS:-8}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout 60 ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_after: $*"; }
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
log "start $RUN after the stop of $AFTER ($H/$AFTER/stop and no trainer of $AFTER), poll 30 s, at most $MAX_HOURS h"
last="-"
while [ "$(date +%s)" -lt "$end" ]; do
  [ -e "$CF/logs/stop_start_after_$RUN" ] && { log "stop file on elisa: end, no start"; exit 1; }
  now=$(x "[ -e $H/$AFTER/stop ] && echo stop || echo nostop; pgrep -c -f -- '--run-name $AFTER( |\$)' || true" | paste -sd' ')
  [ "$now" = "$last" ] || log "box: ${now:-no answer}"
  last=$now
  if [ "$now" = "stop 0" ]; then
    log "$AFTER stopped: start_run.sh $RUN"
    BOX=$BOX BOX_PORT=$PORT RUN=$RUN LABEL=$LABEL ID=$ID CF=$CF BOX_H=$H bash "$HERE/start_run.sh"
    rc=$?
    log "start_run.sh exit code $rc"; exit "$rc"
  fi
  sleep 30
done
log "no stop of $AFTER in $MAX_HOURS h: end, no start"; exit 1
