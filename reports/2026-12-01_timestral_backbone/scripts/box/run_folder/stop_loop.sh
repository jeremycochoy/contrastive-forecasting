#!/bin/bash
# The stops of the run of this folder when a second box trains the heads (cf#513, cf-513s: PR comment 7673052097). For
# each stop k of STOPS, in order:
#   1. The trainer runs to its save of k and ends (supervise.sh and stop_at.sh, as in pause_loop.sh).
#   2. It resumes at once from that save, with no wait for the head and the scores. Thus the GPU generator starts again
#      from the seed at the same steps as with pause_loop.sh.
#   3. At a stop of WAIT_AT, the trainer waits for the file go_<k>k. The runner writes it after the decision on the scores.
# The log is logs/pause_loop.log: the waiter of the runner reads its last line.
#   cd <run folder> && STOPS="50 75 160" WAIT_AT="75" setsid -f nohup bash stop_loop.sh >> logs/pause_loop.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
cd "$R" || exit 2
WAIT_AT="${WAIT_AT:-}"
log() { echo "$(date -u +%FT%TZ) stop_loop: $*"; }
trainer_runs() { pgrep -f -- "train[.]py .*--run-name $RUN( |\$)" > /dev/null; }
have_save() { ls "$R/checkpoints/" 2> /dev/null | grep -q -E "^${RUN}(_r[0-9]+)?_${1}k_optimizer[.]pth\$"; }
runs() { pgrep -f "^bash ([^ ]*/)?$1[.]sh" > /dev/null; }   # a loop of this folder, started with or without its path
log "start: $RUN, stops $STOPS, the trainer waits for a decision at: ${WAIT_AT:-no stop}"
for k in $STOPS; do
  if ! have_save "$k"; then
    if runs supervise || trainer_runs; then
      log "${k}k: the trainer runs to its save of ${k}k (supervise.sh runs: kept)"
    else
      rm -f "$R/stop"
      log "${k}k: the trainer runs to its save of ${k}k"
      setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null
    fi
    runs stop_at || STOP_K=$k setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null
    sleep 60
    until [ -e "$R/stop" ] && ! trainer_runs; do
      if ! trainer_runs && ! runs supervise && [ ! -e "$R/stop" ]; then
        log "${k}k: FAILED: no trainer, no supervise.sh and no stop file (supervise.log): end"; exit 1
      fi
      sleep 10
    done
  fi
  while trainer_runs || runs supervise || runs stop_at; do sleep 5; done   # stop_at.sh ends 30 s after the trainer
  log "${k}k: the trainer is stopped after its save of ${k}k"
  if [[ " $WAIT_AT " == *" $k "* ]]; then
    log "${k}k: the trainer waits for the file go_${k}k (the decision on the scores)"
    until [ -e "$R/go_${k}k" ]; do sleep 20; done
    log "${k}k: go_${k}k is there: the trainer goes on"
  fi
done
log "end: all stops"
