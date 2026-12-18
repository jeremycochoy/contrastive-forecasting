#!/bin/bash
# cf#513, 2026-12-18: wait_event.sh with a filter. It ends at the first new line of logs/events.log after line N that names an
# event of the brief or a problem (HEAD START, STOP COMPLETE, RUN END IN S3, the trainer end, JOBS END, FAILED, OOM, ALARM,
# STOP RULE, PROBLEM, ABORT, CREDIT UNDER), or with a heartbeat line after MAX s. It prints the new lines.
#   bash wait_key_event.sh <N> [MAX]
E=/home/jupyter/cf_runs/cf-513/w32k_fb32/logs/events.log; N=${1:?}; MAX=${2:-3300}; t0=$(date +%s)
KEY='HEAD START|STOP COMPLETE|RUN END IN S3|trainer ended|JOBS END|FAILED|FAIL |OOM|ALARM|STOP RULE|PROBLEM|ABORT|CREDIT UNDER|supervise.sh start'
while :; do
  n=$(wc -l < "$E" 2> /dev/null || echo 0)
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -qE "$KEY"; then sleep 5; tail -n +"$((N + 1))" "$E"; echo "LINES $(wc -l < "$E")"; exit 0; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && { echo "HEARTBEAT no key event for $MAX s; LINES $n"; tail -n +"$((N + 1))" "$E"; exit 0; }
  sleep 15
done
