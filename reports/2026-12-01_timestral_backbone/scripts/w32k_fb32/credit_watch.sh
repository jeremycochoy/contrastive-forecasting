#!/bin/bash
# cf#513, 2026-12-18 (w32k_fb32, run_w32k_p32fb_brief.md; the text of 2026-12-17: credit_watch.sh of w32k_ramp, run_w32k_p16_brief.md): the credit of the vast.ai account each 5 min
# (logs/credit.log). Under 8 USD: one event line (the orchestrator: "If it falls under 8 USD, tell me at once"), then again
# each time it falls 2 USD more.
L=/home/jupyter/cf_runs/cf-513/w32k_fb32/logs; next=8
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"; next=$((next - 2))
  fi
  [ -e /home/jupyter/cf_runs/cf-513/w32k_fb32/STOP_CREDIT_WATCH ] && exit 0
  sleep 300
done
