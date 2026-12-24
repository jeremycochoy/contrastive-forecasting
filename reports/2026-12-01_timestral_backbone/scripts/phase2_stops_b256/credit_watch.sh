#!/bin/bash
# cf#513, 2026-12-16: the credit of the vast.ai account each 5 min (logs/credit.log). Under 15 USD: one event line (the
# orchestrator: "If it falls under 15 USD, tell me at once"), then again each time it falls 5 USD more.
L=/home/jupyter/cf_runs/cf-513/scratch_b256/logs; next=15
while :; do
  c=$(timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$((next - 5))
  fi
  sleep 300
done
