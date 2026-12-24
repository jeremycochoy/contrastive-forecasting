#!/bin/bash
# Move the stop of one run of cf#513 to another save (round 2: the user stops run 2 right after its 25k
# save). It sets STOP_K in run.env of the run (elisa, then the box, with an md5 check), then starts
# stop_at.sh of the run again, because stop_at.sh reads run.env only at its start. The old stop_at.sh
# is the session leader "bash stop_at.sh" with the run folder as its folder. The script refuses a run
# whose STOP_K save exists on the box.
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> STOP_K=<k> bash set_stop_k.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; K="${STOP_K:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 120 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
R=$H/$RUN; E=$CF/box_train/$RUN/run.env
[ -s "$E" ] && grep -q '^STOP_K=' "$E" || fail "no STOP_K line in $E"
n=$(x "ls $R/checkpoints/ | grep -c -E '_${K}k(_optimizer)?[.]pth\$' || true")
[ "$n" = 0 ] || fail "the ${K}k save of $RUN exists on the box ($n files)"
sed -i "s/^STOP_K=.*/STOP_K=\${STOP_K:-$K}/" "$E"
timeout 120 rsync -a -e "ssh -p $PORT $OPTS" "$E" "$BOX:$R/run.env.new" < /dev/null || fail "copy of run.env failed"
[ "$(md5sum < "$E" | cut -c1-32)" = "$(x "md5sum < $R/run.env.new" | cut -c1-32)" ] || fail "run.env md5 MISMATCH"
x "mv $R/run.env.new $R/run.env" || fail "mv of run.env failed"
log "$R/run.env md5 match: $(grep '^STOP_K=' "$E")"
pid=$(x "for p in \$(pgrep -f '^bash stop_at.sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = '$R' ] && [ \"\$(ps -o sid= -p \$p | tr -d ' ')\" = \"\$p\" ] && echo \$p; done; true")
if [ -n "$pid" ]; then x "kill $pid" && log "stop_at.sh $pid of $RUN stopped"; fi
x "cd $R && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
sleep 3
log "stop_at.sh of $RUN: $(x "pgrep -f '^bash stop_at.sh' | paste -sd' '"): $(x "tail -n 1 $R/logs/stop_at.log")"
