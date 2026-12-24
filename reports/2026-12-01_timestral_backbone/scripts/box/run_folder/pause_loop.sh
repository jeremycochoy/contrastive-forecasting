#!/bin/bash
# The stops of the run of this folder on a box where no head fits beside the trainer (cf#513: the run at window 8,192
# on an RTX 5090, cf-513q: the trainer takes 28.3 GB, a head 16.6 GB, the card has 32.6 GB). For each stop k of STOPS,
# in order:
#   1. The trainer runs to its save of k: supervise.sh (a new run, or --resume from the newest whole save) and
#      stop_at.sh with STOP_K=k. stop_at.sh ends the trainer after that save and writes the file stop.
#   2. With the trainer stopped, the head of k trains alone on the GPU (follow_heads.sh with STOPS=k).
#   3. score_loop.sh (it runs for the whole run) makes the 2 scores of k.
#   4. The next stop starts.
# A resume writes the files <run>_r<n>_*. With 0 real rows, a resume takes the seed of the synthetic rows from
# synth_rows_consumed (train.py of 55ac3b8d). The GPU generator starts again from the seed.
#   cd <run folder> && setsid -f nohup bash pause_loop.sh >> logs/pause_loop.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
cd "$R" || exit 2
log() { echo "$(date -u +%FT%TZ) pause_loop: $*"; }
trainer_runs() { pgrep -f -- "train[.]py .*--run-name $RUN( |\$)" > /dev/null; }
have_save() { ls "$R/checkpoints/" 2> /dev/null | grep -q -E "^${RUN}(_r[0-9]+)?_${1}k_optimizer[.]pth\$"; }
scores_of() { ls "$R/results/" 2> /dev/null | grep -c -E "^score_${RUN}(_r[0-9]+)?_${1}k_b4(_c1024)?_[0-9a-f]{8}[.]txt\$"; }
runs() { pgrep -f "^bash ([^ ]*/)?$1[.]sh" > /dev/null; }   # a loop of this folder, started with or without its path
mkdir -p "$R/logs" "$R/results"
log "start: $RUN, stops $STOPS"
runs score_loop || setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null
for k in $STOPS; do
  if [ "$(scores_of "$k")" -ge 2 ]; then log "${k}k: head and 2 scores done before"; continue; fi
  if ! have_save "$k"; then
    if runs supervise || trainer_runs; then   # a start of an earlier pause_loop.sh: keep it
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
      sleep 30
    done
  fi
  while trainer_runs; do sleep 10; done
  log "${k}k: the trainer is stopped (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)); the head of ${k}k"
  STOPS=$k bash follow_heads.sh >> logs/follow_heads.log 2>&1
  [ -s "$R/heads/${k}k.done" ] || { log "${k}k: HEAD FAILED: end"; exit 1; }
  log "${k}k: head done; the 2 scores"
  until [ "$(scores_of "$k")" -ge 2 ]; do
    runs score_loop || { log "${k}k: FAILED: no score loop: end"; exit 1; }
    sleep 60
  done
  log "${k}k: head and 2 scores done"
done
log "end: all stops"
