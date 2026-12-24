#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): wait_event_at.sh of box_at for the runner of cf-513au. It ends at the first event line after line N
# of logs/events.log (it prints the new lines), when jobs_au.sh or credit_watch_au.sh does not run, or after MAX s (the heartbeat:
# then the runner checks the box). The last line: "NEXT <line count>" for the next start.
#   bash wait_event_at.sh [N] [MAX]
L=/home/jupyter/cf_runs/cf-513/runner/box_au/logs; touch "$L/events.log"
N=${1:-$(wc -l < "$L/events.log")}; MAX=${2:-3300}; end=$((SECONDS + MAX))
while [ "$SECONDS" -lt "$end" ]; do
  n=$(wc -l < "$L/events.log")
  if [ "$n" -gt "$N" ]; then sleep 5; n=$(wc -l < "$L/events.log"); tail -n +"$((N + 1))" "$L/events.log" | head -n "$((n - N))"; echo "NEXT $n"; exit 0; fi
  pgrep -f 'bash jobs_au[.]sh' > /dev/null || { echo "WATCH: jobs_au.sh does not run"; echo "NEXT $N"; exit 0; }
  pgrep -f 'bash credit_watch_au[.]sh' > /dev/null || { echo "WATCH: credit_watch_au.sh does not run"; echo "NEXT $N"; exit 0; }
  sleep 20
done
echo "HEARTBEAT $(date -u +%FT%TZ)"; echo "NEXT $N"
