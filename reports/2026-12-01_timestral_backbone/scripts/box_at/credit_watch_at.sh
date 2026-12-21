#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md): credit_watch_as.sh of box_as for cf-513at (only the folder changes). The text of credit_watch_as.sh: credit_watch_ar.sh of box_ar for cf-513as, with no HOLD file. The credit of the
# vast.ai account (shared by cf-513ar, cf-513as and cf-513at) each 10 min in logs/credit.log. The brief: "Each hour, read it. If it falls under 15 USD,
# tell me at once." One event line under 15 USD, then one each time it falls 3 USD more. The stop file STOP_CREDIT_WATCH ends it.
#   setsid -f nohup bash credit_watch_at.sh >> logs/credit_watch.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_at; L=$W/logs; next=15
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$(( next - 3 ))
  fi
  [ -e "$W/STOP_CREDIT_WATCH" ] && exit 0
  sleep 600
done
