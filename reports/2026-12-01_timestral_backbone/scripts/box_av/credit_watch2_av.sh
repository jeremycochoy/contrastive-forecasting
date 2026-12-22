#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md; the order of the orchestrator of about 17:15 UTC: "tell me at once under 60 USD (not 25)"): credit_watch_av.sh with the limit 60 USD. The credit of
# the vast.ai account each 10 min in logs/credit.log. The order: an event line under 60 USD.
# One event line under 60 USD, then one each time it falls 10 USD more. The stop file STOP_CREDIT_WATCH ends it.
#   setsid -f nohup bash credit_watch2_av.sh >> logs/credit_watch.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs; next=60
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$(( next - 10 ))
  fi
  [ -e "$W/STOP_CREDIT_WATCH" ] && exit 0
  sleep 600
done
