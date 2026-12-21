#!/bin/bash
# cf#513, 2026-12-21: wait_event.sh of w32k_fb32 for cf-513ar (the events log of runner/box_ar). The text of 2026-12-17:
# wait for the next lines of logs/events.log after line N, print them, end. A heartbeat line ends it
# after MAX s with no event (default 3,300 s), so the runner checks the box at least each hour.
#   bash wait_event.sh <N> [MAX]
E=/home/jupyter/cf_runs/cf-513/runner/box_ar/logs/events.log; N=${1:?}; MAX=${2:-3300}; t0=$(date +%s)
while :; do
  n=$(wc -l < "$E" 2> /dev/null || echo 0)
  if [ "$n" -gt "$N" ]; then sleep 5; tail -n +"$((N + 1))" "$E"; echo "LINES $(wc -l < "$E")"; exit 0; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && { echo "HEARTBEAT no event for $MAX s; LINES $n"; exit 0; }
  sleep 15
done
