#!/bin/bash
# Wait for a new key line in logs/events.log after line N (a stop complete, a run end, an alarm or a failure), print the
# new lines and end. A notification for the runner agent.
#   bash wait_key_event.sh <N> [<max seconds>]
F=/home/jupyter/cf_runs/cf-513/scratch_b256/logs/events.log; N=$1; END=$(( $(date +%s) + ${2:-3000} ))
K="STOP COMPLETE|RUN END|ABORT|FAILED|PROBLEM|ALARM|STOPPED|CREDIT|P2X"
while ! tail -n +$((N + 1)) "$F" | grep -q -E "$K" && [ "$(date +%s)" -lt "$END" ]; do sleep 15; done
tail -n +$((N + 1)) "$F" | cut -c1-300; echo "events.log lines: $(wc -l < "$F")"
