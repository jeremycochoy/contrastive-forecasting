#!/bin/bash
# cf#513, 2026-12-21: one SSH test of cf-513as each 30 s from elisa (the box gave "No route to host" for about 1 min at 16:50 UTC).
# It writes one line for each change of state (up or down) to logs/link_monitor.log. The stop file STOP_LINK_MONITOR ends it.
#   setsid -f nohup bash link_monitor_as.sh >> logs/link_monitor.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_as
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o BatchMode=yes -o LogLevel=ERROR"
last=""; since=$(date +%s); n=0; down=0
while [ ! -e "$W/STOP_LINK_MONITOR" ]; do
  if timeout 30 ssh -n $O -p 40696 root@71.185.123.229 true 2> /dev/null; then s=up; else s=down; down=$((down + 1)); fi
  n=$((n + 1))
  if [ "$s" != "$last" ]; then echo "$(date -u +%FT%TZ) $s (the state before: ${last:-none} for $(( $(date +%s) - since )) s; tests $n, down $down)"; last=$s; since=$(date +%s); fi
  sleep 30
done
echo "$(date -u +%FT%TZ) end: tests $n, down $down"
