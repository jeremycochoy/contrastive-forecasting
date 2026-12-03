#!/bin/bash
# The first-save check of a run of 4,096 values of cf#513 (run brief of round 4), at its first save. Each 60 s it looks
# for the optimizer file of the save FIRST (default 5k) of RUN on the box. 60 s after that file, it runs
# first_save_check.sh on the box (the pair loads; a head of 200 steps; the raw B4 forecasts of the 97 configurations
# with the full context and with --context 1024) with setsid on the box, waits for its last line, then copies its
# folder (no .pth file) to $CF/first_save/<run>/. It ends after MAX_HOURS with no save, or at the file
# $CF/logs/stop_first_save_<run>.
#   RUN=<run> BOX=root@<ip> BOX_PORT=<port> \
#     setsid -f nohup bash first_save_after.sh >> $CF/logs/first_save_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${RUN:?}"; BOX="${BOX:?}"; PORT="${BOX_PORT:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
FIRST="${FIRST:-5}"; MAX_HOURS="${MAX_HOURS:-12}"
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout "${T:-60}" ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) first_save_after: $*"; }
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
log "$RUN: wait for the ${FIRST}k save on the box, poll 60 s, at most $MAX_HOURS h"
save=""
while [ -z "$save" ]; do
  [ "$(date +%s)" -lt "$end" ] || { log "no ${FIRST}k save in $MAX_HOURS h: end"; exit 1; }
  [ -e "$CF/logs/stop_first_save_$RUN" ] && { log "stop file on elisa: end"; exit 1; }
  opt=$(x "ls -t $H/$RUN/checkpoints/${RUN}_${FIRST}k_optimizer.pth $H/$RUN/checkpoints/${RUN}_r[0-9]*_${FIRST}k_optimizer.pth 2> /dev/null | head -n 1")
  [ -n "$opt" ] && save=${opt%_optimizer.pth}.pth || sleep 60
done
log "save: $save; wait 60 s (the trainer writes the optimizer file after the backbone)"
sleep 60
CODE=$H/$(x "cut -d' ' -f4 $H/setup_done_$RUN")
F=$H/first_save/$RUN
log "first_save_check.sh $CODE $save $F (setsid on the box; poll 60 s for its last line, at most 3 h)"
x "cd $H/first_save && setsid -f nohup bash first_save_check.sh $CODE $save $F > /dev/null 2>&1 < /dev/null"
done_end=$(( $(date +%s) + 3 * 3600 ))
until x "grep -q 'FIRST-SAVE CHECK:' $F/first_save_check.txt" 2> /dev/null; do
  [ "$(date +%s)" -lt "$done_end" ] || { log "no end of the check in 3 h"; break; }
  sleep 60
done
mkdir -p "$CF/first_save"
timeout 300 rsync -a --exclude='*.pth' -e "ssh -p $PORT $O" "$BOX:$H/first_save/$RUN/" "$CF/first_save/$RUN/" < /dev/null \
  || log "copy of $H/first_save/$RUN to elisa failed"
grep -E "load:|exit code|context|NaN|time|CHECK" "$CF/first_save/$RUN/first_save_check.txt" 2> /dev/null | while read -r l; do log "$l"; done
log "end"
