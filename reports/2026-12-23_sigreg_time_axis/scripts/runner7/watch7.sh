#!/bin/bash
# cf#528 λ=1/10 (the cf#528 orchestrator, 2026-12-27 11:2x UTC: "Find a stop fast: a small background watcher that checks the box
# every 2 minutes (ssh with a short timeout, or the instance state) and writes a line when the box stops. Then a long probe cannot
# hide a stop."). Each 120 s: ssh to the box of box.env with a timeout of 15 s. After 2 failed tries in a row: the state of the
# instance (vastrun-status --json, read only), one line BOX DOWN, and the end. After MAX seconds with no stop: one line WATCH END
# (a background task of Claude Code: one notice at its end; the runner starts it again).
#   bash watch7.sh [MAX seconds, 3500] >> logs/watch7.log
MAX=${1:-3500}; W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$W/box.env" || exit 2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o BatchMode=yes -o LogLevel=ERROR"
t0=$(date +%s); bad=0
while :; do
  if timeout 25 ssh -n $O -p "$P" "$B" true 2> /dev/null; then bad=0; else bad=$((bad + 1)); fi
  if [ "$bad" -ge 2 ]; then
    st=$(timeout 90 vastrun-status --json 2> /dev/null | python3 -c "
import json, sys
d = json.load(sys.stdin)
for r in (d if isinstance(d, list) else d.get('instances', [])):
    if str(r.get('id')) == sys.argv[1]:
        print(r.get('actual_status'), r.get('intended_status'), r.get('cur_state'), 'min_bid', r.get('min_bid'))
" "$ID" 2> /dev/null)
    echo "$(date -u +%FT%TZ) BOX DOWN: $LABEL ($ID): 2 failed ssh tries in a row; vast: ${st:-no row}"
    exit 0
  fi
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then echo "$(date -u +%FT%TZ) WATCH END: $LABEL up for $((MAX / 60)) min"; exit 0; fi
  sleep 120
done
