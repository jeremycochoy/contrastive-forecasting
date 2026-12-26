#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 09:45 UTC: "tell me if it falls under 40 USD"): the vast credit each 10 min in
# logs/credit.log; one event under 40 USD, then one each time it falls 5 USD more. The file STOP_WATCH ends it.
#   setsid -f nohup bash credit_watch_bk.sh >> logs/credit_watch_bk.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; next=40
while [ ! -e "$W/STOP_WATCH" ]; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) ${c:-none}" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$(( next - 5 ))
  fi
  sleep 600
done
