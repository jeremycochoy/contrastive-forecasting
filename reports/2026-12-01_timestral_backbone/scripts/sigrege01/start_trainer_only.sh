#!/bin/bash
# Start the trainer of a run of cf#513 on its box, with no head and no score there (the heads and the scores run on a
# head box: head_box_start.sh). It is start_run.sh with these changes: only supervise.sh and stop_at.sh (STOP_K of
# run.env) start on the box, the query scripts of the waiter go to the box, and the elisa puller copies each save to S3
# with the optimizer files of KEEP.
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> LABEL=<label> ID=<vast id> KEEP=10,20,... SAVES="5 10 ..." bash start_trainer_only.sh
set -euo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"; KEEP="${KEEP:?}"; SAVES="${SAVES:?}"
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout 120 ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
[ "$(x "cut -d' ' -f1-2 $H/setup_done_$RUN 2>/dev/null" || true)" = "run $RUN" ] || { log "ABORT: no setup_done_$RUN"; exit 2; }
# ALLOW_HEADS=1 (2026-12-15, the move of the d192h8 run to cf-513ah): heads or scores may run beside the new trainer; a train.py may not.
if [ -n "${ALLOW_HEADS:-}" ]; then
  [ "$(x "pgrep -c -f 'python3 .*/[t]rain[.]py ' || true")" = 0 ] || { log "ABORT: a trainer runs on the box"; exit 2; }
else
  [ "$(x "pgrep -c -f 'python3 .*/([t]rain|[t]rain_head|[s]core)[.]py ' || true")" = 0 ] || { log "ABORT: a job runs on the GPU of the box"; exit 2; }
fi
[ ! -e "$CF/logs/stop_pull_$RUN" ] || { log "ABORT: a puller stop file exists"; exit 2; }
scp -q -P "$PORT" $O "$CF/runner/query_run.sh" "$CF/runner/query_resume.sh" "$CF/runner/query_pause.sh" "$BOX:$H/"
R=$H/$RUN
x "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
sleep 3
pids=$(x "for s in supervise.sh stop_at.sh; do pgrep -f \"^bash \$s\" -n || echo none; done" | paste -sd' ')
log "started on the box: supervise, stop_at: $pids"
STOPS="$SAVES" S3_ARGS="--card cf-513 --keep-optimizer $KEEP --every-save --folder checkpoints" MAX_HOURS=60 \
  RUN=$RUN LABEL=$LABEL ID=$ID BOX=$BOX BOX_PORT=$PORT CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $PORT $BOX" "$RUN" "$pids" >> "$CF/boxes.tsv"
