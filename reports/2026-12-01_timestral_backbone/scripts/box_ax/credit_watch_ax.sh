#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): credit_watch_aw.sh of box_aw for cf-513ax, with the limit of this brief: 40 USD (the
# credit is shared with the other boxes of the account). The credit of the vast.ai account each 10 min in logs/credit.log. The brief:
# "Each hour, read the vast credit. If it falls under 40 USD, tell me at once." One event line under 40 USD, then one each time it
# falls 5 USD more. The stop file STOP_CREDIT_WATCH ends it.
#   setsid -f nohup bash credit_watch_ax.sh >> logs/credit_watch.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_ax; L=$W/logs; next=40
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$(( next - 5 ))
  fi
  [ -e "$W/STOP_CREDIT_WATCH" ] && exit 0
  sleep 600
done
