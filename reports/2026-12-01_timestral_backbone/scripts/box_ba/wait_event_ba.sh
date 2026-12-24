#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the waiter of the runner of cf-513ba. It ends when logs/events.log has more than
# <N> lines (it prints the new lines), or after <MAX> seconds (default 3300: the hourly credit read of the brief).
#   bash wait_event_ba.sh <N> [MAX]
L=/home/jupyter/cf_runs/cf-513/runner/box_ba/logs; N=${1:?}; MAX=${2:-3300}; end=$(( $(date +%s) + MAX ))
while [ "$(wc -l < "$L/events.log" 2> /dev/null || echo 0)" -le "$N" ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "$(date -u +%FT%TZ) waiter: no new event in $MAX s (events.log: $N lines)"; exit 0; }
  sleep 15
done
sleep 5; tail -n +$((N + 1)) "$L/events.log"
