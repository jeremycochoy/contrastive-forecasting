#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): credit_watch.sh of w32k_fb32 for cf-513ar: the credit of the vast.ai account each 10 min
# (logs/credit.log). v2 (the orchestrator, about 13:10 UTC): "Tell me at once when the credit falls under 15 USD. If it falls under
# 8 USD with no top-up: start no new head or score, let the running jobs end, keep each save in S3 through elisa, and tell me."
# One event line under 15 USD, under 10 USD (the brief), and under 8 USD: then it also writes logs/HOLD_jobs (jobs_ar.sh starts
# no new job). After 8 USD, one event line each time the credit falls 2 USD more. The stop file STOP_CREDIT_WATCH ends it.
W=/home/jupyter/cf_runs/cf-513/runner/box_ar; L=$W/logs; LIMITS="15 10 8"
while :; do
  c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
  echo "$(date -u +%FT%TZ) $c" >> "$L/credit.log"
  next=${LIMITS%% *}
  if [ -n "$c" ] && [ -n "$next" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $next else 1)"; then
    if [ "$next" -le 8 ]; then
      touch "$L/HOLD_jobs"
      echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD; logs/HOLD_jobs written: no new head or score, the running jobs end" >> "$L/events.log"
      LIMITS="$(( next - 2 ))"
    else
      echo "$(date -u +%FT%TZ) CREDIT UNDER $next USD: $c USD" >> "$L/events.log"
      LIMITS="${LIMITS#* }"; [ "$LIMITS" = "$next" ] && LIMITS=""
    fi
  fi
  [ -e "$W/STOP_CREDIT_WATCH" ] && exit 0
  sleep 600
done
