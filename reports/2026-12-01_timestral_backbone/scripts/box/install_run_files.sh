#!/bin/bash
# Put new copies of files of the run folder of elisa ($CF/box_train/<run>) on the box of the run (cf#513,
# round 3: the Hub token). Each file goes to <file>.new, its md5 must be the md5 of elisa, then mv puts it
# in place: a running bash keeps its old copy (it reads a script by byte offset). Then, with RESTART=1,
# it starts the head follower and the score loop again: it stops only the session leader of each (the
# running head of a follower and the running score of a loop continue), and it starts no new score loop
# while a score runs (that loop writes results/score_*.txt at the end of its score).
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> FILES="run.env run.sh ..." [RESTART=1] bash install_run_files.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; FILES="${FILES:?}"; RESTART="${RESTART:-0}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 120 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
R=$H/$RUN; D=$CF/box_train/$RUN
for f in $FILES; do
  [ -s "$D/$f" ] || fail "no $D/$f"
  timeout 120 rsync -a -e "ssh -p $PORT $OPTS" "$D/$f" "$BOX:$R/$f.new" < /dev/null || fail "copy of $f failed"
  [ "$(md5sum < "$D/$f" | cut -c1-32)" = "$(x "md5sum < $R/$f.new" | cut -c1-32)" ] || fail "$f md5 MISMATCH"
  x "mv $R/$f.new $R/$f" || fail "mv of $f failed"
  log "$R/$f: md5 match ($(md5sum < "$D/$f" | cut -c1-8)), in place"
done
[ "$RESTART" = 1 ] || exit 0
x "R=$R
leader() { for p in \$(pgrep -f \"^bash \$1\"); do [ \"\$(readlink /proc/\$p/cwd)\" = \"\$R\" ] && [ \"\$(ps -o sid= -p \$p | tr -d ' ')\" = \"\$p\" ] && echo \$p; done; }
for p in \$(leader follow_heads.sh); do kill \$p && echo \"\$(date -u +%FT%TZ) follower \$p stopped (its running head continues)\"; done
cd \$R && setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null
if [ \"\$(pgrep -c -f 'python3 .*/[s]core[.]py ')\" = 0 ]; then
  for p in \$(leader score_loop.sh); do kill \$p && echo \"\$(date -u +%FT%TZ) score loop \$p stopped\"; done
  setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null
else echo \"\$(date -u +%FT%TZ) a score runs: the score loop stays\"; fi
sleep 3
echo \"\$(date -u +%FT%TZ) leaders: follower \$(leader follow_heads.sh), score loop \$(leader score_loop.sh); heads running: \$(pgrep -c -f 'python3 .*/[t]rain_head[.]py ')\"
tail -n 1 logs/follow_heads.log; tail -n 1 logs/score_loop.log"
