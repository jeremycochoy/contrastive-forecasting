#!/bin/bash
# Wait for new lines in logs/events.log (after line N), print them and end. A notification for the runner agent.
#   bash wait_event.sh <N> [<max seconds, 7000>]
F=/home/jupyter/cf_runs/cf-513/scratch_b256/logs/events.log; N=$1; END=$(( $(date +%s) + ${2:-7000} ))
while [ "$(wc -l < "$F")" -le "$N" ] && [ "$(date +%s)" -lt "$END" ]; do sleep 15; done
tail -n +$((N + 1)) "$F"; echo "events.log lines: $(wc -l < "$F")"
