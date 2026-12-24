#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md): credit_watch_av.sh of box_av for cf-513aw, with the limit of this brief (the same: 25 USD; the credit is shared with cf-513av). The credit of
# the vast.ai account each 10 min in logs/credit.log. The brief: "Each hour, read it. If it falls under 25 USD, tell me at once."
# One event line under 25 USD, then one each time it falls 5 USD more. The stop file STOP_CREDIT_WATCH ends it.
#   setsid -f nohup bash credit_watch_aw.sh >> logs/credit_watch.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_aw; L=$W/logs; next=25
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$(( next - 5 ))
  fi
  [ -e "$W/STOP_CREDIT_WATCH" ] && exit 0
  sleep 600
done
