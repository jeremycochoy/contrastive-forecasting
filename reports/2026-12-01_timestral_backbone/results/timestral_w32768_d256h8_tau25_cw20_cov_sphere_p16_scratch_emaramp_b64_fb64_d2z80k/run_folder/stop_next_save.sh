#!/bin/bash
# cf#513, 2026-12-16: the stop rule of run_w32k_ramp_brief.md ("stop the trainer right after its next save"). It reads
# the newest whole save of the run of this folder at its start, waits for a newer save whose backbone and optimizer
# file both load (torch.load on the CPU), then writes the file stop (supervise.sh then starts no trainer) and sends
# SIGTERM to the PID of trainer.pid (stop_at.sh with the next save in place of STOP_K).
#   cd <run folder> && setsid -f nohup bash stop_next_save.sh "<reason>" >> logs/stop_next_save.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
log() { echo "$(date -u +%FT%TZ) stop_next_save: $*"; }
newest() { ls "$R"/checkpoints/ 2> /dev/null | grep -E "^${RUN}(_r[0-9]+)?_[0-9]+k_optimizer\.pth$" | sed -E 's/.*_([0-9]+)k_optimizer\.pth$/\1/' | sort -n | tail -n 1; }
start=$(newest); start=${start:--1}
log "the reason: ${1:-none}; the newest save at the start: ${start}k; wait for a newer save"
while true; do
  [ -e "$R/stop" ] && { log "a stop file exists (the trainer ended before): end"; exit 0; }
  k=$(newest)
  if [ -n "$k" ] && [ "$k" -gt "$start" ]; then
    opt=$(ls "$R"/checkpoints/"$RUN"_"$k"k_optimizer.pth "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null | tail -n 1)
    bb="${opt%_optimizer.pth}.pth"
    if OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$bb" "$opt" > "$R/logs/stop_next_save_check.txt" 2>&1; then
      touch "$R/stop"
      pid=$(cat "$R/trainer.pid" 2> /dev/null)
      log "$(basename "$bb") and its optimizer file load ($(cat "$R/logs/stop_next_save_check.txt")): stop file written, SIGTERM to the trainer $pid"
      [ -n "$pid" ] && kill -TERM "$pid"
      sleep 30
      [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null && { log "the trainer runs after 30 s: SIGKILL"; kill -KILL "$pid"; }
      log "end"; exit 0
    fi
  fi
  sleep 15
done
