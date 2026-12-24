#!/bin/bash
# Start a run of cf#513 with pause_loop.sh on its box (the runs at window 8,192 on an RTX 5090: no head fits beside the
# trainer). It refuses a box with no setup_done_<run> and a box where a trainer of the run runs. It starts pause_loop.sh
# on the box (which starts supervise.sh, stop_at.sh, the heads and score_loop.sh in order), the box query scripts for
# the waiter, the elisa puller pull_box.sh, and the line of the box in $CF/boxes.tsv.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> ID=<vast id> bash start_pause_run.sh
set -euo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
x() { timeout 120 ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
[ "$(x "cut -d' ' -f1-2 $H/setup_done_$RUN 2>/dev/null" || true)" = "run $RUN" ] || { log "ABORT: no setup_done_$RUN"; exit 2; }
[ "$(x "pgrep -c -f -- '--run-name $RUN( |\$)' || true")" = 0 ] || { log "ABORT: a trainer of $RUN runs"; exit 2; }
[ ! -e "$CF/logs/stop_pull_$RUN" ] || { log "ABORT: a puller stop file exists: $CF/logs/stop_pull_$RUN"; exit 2; }
scp -q -P "$PORT" $O "$CF/runner/query_run.sh" "$CF/runner/query_resume.sh" "$CF/runner/query_pause.sh" "$BOX:$H/"
x "mkdir -p $H/$RUN/logs $H/$RUN/heads && cd $H/$RUN && setsid -f nohup bash pause_loop.sh >> logs/pause_loop.log 2>&1 < /dev/null"
sleep 5
pids=$(x "pgrep -f '^bash pause_loop.sh' -n; pgrep -f '^bash ([^ ]*/)?score_loop.sh' -n || true" | paste -sd' ')
log "started on the box: pause_loop.sh, score_loop.sh: $pids"
STOPS="$(seq -s ' ' 5 5 320)" S3_ARGS="--card cf-513 --keep-optimizer 10,25,50,75,160,240,320 --every-save --folder checkpoints --heads" \
  RUN=$RUN LABEL=$LABEL ID=$ID BOX=$BOX BOX_PORT=$PORT CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box.sh" >> "$CF/logs/pull_$RUN.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_$RUN.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $PORT $BOX" "$RUN" "$pids" >> "$CF/boxes.tsv"
log "boxes.tsv: $(tail -n 1 "$CF/boxes.tsv")"
