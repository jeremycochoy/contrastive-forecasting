#!/bin/bash
# cf#513, 2026-12-21: oom_guard.sh of w32k_c_rep1c for a small run (TAG S64 or S128). Each 5 s it reads train.log of the run.
# At a line "OutOfMemoryError", it writes the file stop of the run folder (supervise.sh then starts no trainer), prints one
# line and ends. It also ends when the file stop exists for another cause.
#   setsid -f nohup bash oom_guard_small.sh <TAG> >> logs/oom_guard_<TAG>.log 2>&1 < /dev/null
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
echo "$(date -u +%FT%TZ) oom_guard ($TAG): start"
while true; do
  if grep -q "OutOfMemoryError" "$D/logs/train.log" 2> /dev/null; then
    touch "$D/stop"
    echo "$(date -u +%FT%TZ) oom_guard ($TAG): OUT OF MEMORY in train.log: stop file written, no new start"
    exit 1
  fi
  [ -e "$D/stop" ] && { echo "$(date -u +%FT%TZ) oom_guard ($TAG): the file stop exists (another cause): end"; exit 0; }
  sleep 5
done
