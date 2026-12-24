#!/bin/bash
# Start one run of cf#513 on its box (start_box.sh of #482 and start_run.sh of #489, adapted to the
# clean code). It refuses a box with no setup_done_<run> and a box where the trainer of the run runs.
# Then it starts, in the run folder of the box ($H/<run>, setsid):
#   1. supervise.sh: the trainer (run.sh), again with --resume after a crash (MAX_STARTS starts).
#   2. stop_at.sh: the end of the trainer right after its save of STOP_K (100k).
#   3. follow_heads.sh: the head of #486 at each stop (at most 2 at one time).
#   4. score_loop.sh: the score of each head (score.env: the score code and the decodes).
# Then the elisa puller pull_box.sh, and the line of the box in $CF/boxes.tsv (with the box PIDs).
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> LABEL=<label> ID=<vast id> bash start_run.sh
set -euo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
MAX_STARTS="${MAX_STARTS:-20}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout 120 ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
[ "$(x "cut -d' ' -f1-2 $H/setup_done_$RUN 2>/dev/null" || true)" = "run $RUN" ] \
  || { log "ABORT: no successful setup_box.sh of $RUN on the box ($H/setup_done_$RUN)"; exit 2; }
[ "$(x "pgrep -c -f -- '--run-name $RUN( |\$)' || true")" = 0 ] || { log "ABORT: a trainer of $RUN runs on the box"; exit 2; }
R=$H/$RUN
x "mkdir -p $R/logs && cd $R && MAX_STARTS=$MAX_STARTS setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null"
x "cd $R && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
x "cd $R && setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null"
x "cd $R && setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null"
sleep 3
pids=$(x "for s in supervise.sh stop_at.sh follow_heads.sh score_loop.sh; do pgrep -f \"^bash \$s\" -n || echo none; done" | paste -sd' ')
log "started on the box: supervise, stop_at, follow_heads, score_loop: $pids"
mkdir -p "$CF/logs"
RUN=$RUN LABEL=$LABEL ID=$ID BOX=$BOX BOX_PORT=$PORT CF=$CF \
  setsid -f nohup bash "$HERE/pull_box.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $PORT $BOX" "$RUN" "$pids" >> "$CF/boxes.tsv"
log "boxes.tsv: $(tail -n 1 "$CF/boxes.tsv")"
