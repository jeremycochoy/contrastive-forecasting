#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44: wait for the next events of c144 on cf-528i (a background task of Claude Code: one notice
# at its end). wait5.sh of runner5 with the host of box.env and the queue folder /workspace/runner6. The text of runner5:
# cf#528 L_align 1: wait for the next events of the 2 runs on cf-528h (a background task of Claude Code: one notice at its end).
# wait4.sh of runner4 for one box: the box events of jobs5.py (/workspace/runner5/events.log) and the elisa events of start5.sh
# and pull5.sh (logs/events_elisa*.log), but the job starts and the good copies. It ends after the first new lines, or after MAX
# seconds with the line "no event" and the last heartbeat of jobs5.py (the step and the rate of each trainer, the GPUs).
# After 10 min of failed ssh: the line BOX UNREACHABLE. State in logs/wait5.state (a line prints one time).
# 04:3x UTC: only a line of WAKE ends the wait (a score, an alarm, a failure, an end); the other lines (HEAD END) wait in a
# buffer and print with the next line of WAKE, or at MAX.
#   bash wait6.sh [MAX seconds, 3300]
MAX=${1:-3300}; W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$W/box.env" || exit 2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
S=$W/logs/wait6.state; touch "$S"
skip='\] (HEAD START|SCORE START) | EVENT COPY [^P]|^[^ ]+ COPY (checkpoints|heads)/'
get() { awk -v k="$1" '$1 == k {print $2}' "$S"; }
put() { grep -v -F "$1 " "$S" > "$S.tmp"; echo "$1 $2" >> "$S.tmp"; mv "$S.tmp" "$S"; }
WAKE='SCORE END|FAILED|ALARM|TRAINER END|RUN END|QUEUE END|END CHECK|ABORT|DESTROYED|TONK|UNREACHABLE|PROBLEM|PULL END'
t0=$(date +%s); fail=""; buf=""
while :; do
  got=""
  out=$(timeout 90 ssh -n $O -p "$P" "$B" "cat /workspace/runner6/events.log 2> /dev/null; echo __END__" 2> /dev/null)
  if [[ "$out" == *__END__* ]]; then
    n0=$(get box); n0=${n0:-0}
    lines=$(sed '/^__END__$/d' <<< "$out"); n=$(grep -c . <<< "$lines")
    if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" <<< "$lines" | grep -v -E "$skip" | sed "s/^/[box] /"); put box "$n"; [ -n "$new" ] && { buf="$buf$new"$'\n'; grep -q -E "$WAKE" <<< "$new" && got=1; }; fi
    fail=""
  else
    [ -z "$fail" ] && fail=$(date +%s)
    [ $(( $(date +%s) - fail )) -ge 600 ] && { buf="$buf$(date -u +%FT%TZ) BOX UNREACHABLE: $LABEL, no ssh answer since $(date -u -d @"$fail" +%H:%M) UTC"$'\n'; got=1; }
  fi
  for f in "$W"/logs/events_elisa*.log; do
    [ -e "$f" ] || continue
    k=$(basename "$f"); n0=$(get "$k"); n0=${n0:-0}; n=$(grep -c . "$f")
    if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" "$f" | grep -v -E "$skip" | sed "s/^/[$k] /"); put "$k" "$n"; [ -n "$new" ] && { buf="$buf$new"$'\n'; got=1; }; fi
  done
  [ -n "$got" ] && { printf %s "$buf"; exit 0; }
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then
    printf %s "$buf"; echo "$(date -u +%FT%TZ) no event to wake in $((MAX / 60)) min; the box: $(timeout 60 ssh -n $O -p "$P" "$B" "grep heartbeat /workspace/runner6/jobs6.log | tail -n 1 | cut -c1-700" 2> /dev/null || echo unreachable)"
    exit 0
  fi
  sleep 60
done
