#!/bin/bash
# Ends the trainer of this folder right after its save at STOP_K thousand steps (cf#513: the 100k save
# of a 166k schedule). When the backbone and its optimizer file of that save both load (torch.load on
# the CPU), it writes the file stop (supervise.sh then starts no trainer), and sends SIGTERM to the PID
# of trainer.pid. The puller copies the pair to S3 (--keep-optimizer STOP_K).
#   cd <run folder> && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
log() { echo "$(date -u +%FT%TZ) stop_at: $*"; }
log "waiting for the ${STOP_K}k save of $RUN"
while true; do
  for opt in "$R"/checkpoints/"$RUN"_"$STOP_K"k_optimizer.pth "$R"/checkpoints/"$RUN"_r[0-9]*_"$STOP_K"k_optimizer.pth; do
    [ -e "$opt" ] || continue
    bb="${opt%_optimizer.pth}.pth"
    if OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$bb" "$opt" > "$R/logs/stop_at_check.txt" 2>&1; then
      touch "$R/stop"
      pid=$(cat "$R/trainer.pid" 2>/dev/null)
      log "$(basename "$bb") and its optimizer file load ($(cat "$R/logs/stop_at_check.txt")): stop file written, SIGTERM to the trainer $pid"
      [ -n "$pid" ] && kill -TERM "$pid"
      sleep 30
      kill -0 "$pid" 2> /dev/null && { log "the trainer runs after 30 s: SIGKILL"; kill -KILL "$pid"; }
      log "end"; exit 0
    fi
  done
  sleep 15
done
