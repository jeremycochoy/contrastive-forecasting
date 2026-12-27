#!/bin/bash
# cf#528 λ=1/10: wait for the next events of lambda10 on cf-528j (a background task of Claude Code: one notice at its end). wait6.sh
# of runner6 with the queue folder /workspace/runner7 (jobs7.py), and 2 changes:
#   - WAKE also has HEAD END (the orchestrator: "Send me the real head rate after the first head (80k)") and HEAD GUARD (the cost
#     guard of each head; NO MORE HEADS).
#   - The spot box: each 5 min, the state of the instance of box.env (vastrun-status --json, read only): a line SPOT when a state
#     is not "running" (outbid: intended_status stopped) or when its min_bid is 0.50 USD/h or more (the bid is 0.52).
# It ends after the first new lines of WAKE, or after MAX seconds with the line "no event" and the last heartbeat of jobs7.py.
# After 10 min of failed ssh: the line BOX UNREACHABLE. State in logs/wait7.state (a line prints one time).
#   bash wait7.sh [MAX seconds, 3300]
MAX=${1:-3300}; W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$W/box.env" || exit 2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
S=$W/logs/wait7.state; touch "$S"
skip='\] (HEAD START|SCORE START) | EVENT COPY [^P]|^[^ ]+ COPY (checkpoints|heads)/'
get() { awk -v k="$1" '$1 == k {print $2}' "$S"; }
put() { grep -v -F "$1 " "$S" > "$S.tmp"; echo "$1 $2" >> "$S.tmp"; mv "$S.tmp" "$S"; }
WAKE='SCORE END|FAILED|ALARM|TRAINER END|HEAD END|HEAD GUARD|RUN END|QUEUE END|END CHECK|ABORT|DESTROYED|TONK|UNREACHABLE|PROBLEM|PULL END|SPOT'
spot() {  # the state and the min_bid of the instance, or nothing
  timeout 90 vastrun-status --json 2> /dev/null | python3 -c "
import json, sys
d = json.load(sys.stdin)
for r in (d if isinstance(d, list) else d.get('instances', [])):
    if str(r.get('id')) == sys.argv[1]:
        print(r.get('actual_status'), r.get('intended_status'), r.get('cur_state'), r.get('next_state'), r.get('min_bid'), r.get('dph_base'), r.get('is_bid'))
" "$ID" 2> /dev/null
}
t0=$(date +%s); fail=""; buf=""; last_spot=0
while :; do
  got=""
  out=$(timeout 90 ssh -n $O -p "$P" "$B" "cat /workspace/runner7/events.log 2> /dev/null; echo __END__" 2> /dev/null)
  if [[ "$out" == *__END__* ]]; then
    n0=$(get box); n0=${n0:-0}
    lines=$(sed '/^__END__$/d' <<< "$out"); n=$(grep -c . <<< "$lines")
    if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" <<< "$lines" | grep -v -E "$skip" | sed "s/^/[box] /"); put box "$n"; [ -n "$new" ] && { buf="$buf$new"$'\n'; grep -q -E "$WAKE" <<< "$new" && got=1; }; fi
    fail=""
  else
    [ -z "$fail" ] && fail=$(date +%s)
    [ $(( $(date +%s) - fail )) -ge 600 ] && { buf="$buf$(date -u +%FT%TZ) BOX UNREACHABLE: $LABEL, no ssh answer since $(date -u -d @"$fail" +%H:%M) UTC; vast: $(spot)"$'\n'; got=1; }
  fi
  if [ $(( $(date +%s) - last_spot )) -ge 300 ] || [ -n "$fail" ]; then
    last_spot=$(date +%s); st=$(spot)
    if [ -n "$st" ]; then
      read -r a i c nx mb db ib <<< "$st"
      # the min_bid alarm only for a spot box (is_bid True; cf-528m is on demand)
      if [ "$a $i $c $nx" != "running running running running" ] || { [ "$ib" = True ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.50 else 1)" "$mb" 2> /dev/null; }; then
        buf="$buf$(date -u +%FT%TZ) SPOT: $LABEL actual $a, intended $i, cur $c, next $nx, min_bid $mb, price $db, spot $ib"$'\n'; got=1
      fi
    fi
  fi
  for f in "$W"/logs/events_elisa*.log; do
    [ -e "$f" ] || continue
    k=$(basename "$f"); n0=$(get "$k"); n0=${n0:-0}; n=$(grep -c . "$f")
    if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" "$f" | grep -v -E "$skip" | sed "s/^/[$k] /"); put "$k" "$n"; [ -n "$new" ] && { buf="$buf$new"$'\n'; got=1; }; fi
  done
  [ -n "$got" ] && { printf %s "$buf"; exit 0; }
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then
    printf %s "$buf"; echo "$(date -u +%FT%TZ) no event to wake in $((MAX / 60)) min; the box: $(timeout 60 ssh -n $O -p "$P" "$B" "grep heartbeat /workspace/runner7/jobs7.log | tail -n 1 | cut -c1-700" 2> /dev/null || echo unreachable); vast: $(spot)"
    exit 0
  fi
  sleep 60
done
