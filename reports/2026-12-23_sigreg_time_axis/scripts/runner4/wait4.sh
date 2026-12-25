#!/bin/bash
# cf#528 4 runs: wait for the next event of the runs (the background task of Claude Code: one notice at its end). The watch of
# watch4.sh (the box events of jobs4.py, the elisa events of start4.sh and pull4.sh, but the job starts and the good copies),
# but it ends after the first new lines, or after MAX seconds with the line "no event" and a short state of the box.
# State in logs/watch4.state (shared with watch4.sh: a line prints one time).
#   bash wait4.sh [MAX seconds, 3300]
MAX=${1:-3300}; B=root@76.71.90.228; P=40325; W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
S=$W/logs/watch4.state; touch "$S"
# the boxes (name:user@host:port): a box with no events.log yet gives no line
BOXES=${BOXES:-"cf-528e:root@76.71.90.228:40325 cf-528f:root@82.141.118.45:17363 cf-528g:root@154.59.156.9:28988"}
skip='\] (HEAD START|SCORE START) | EVENT COPY [^P]|^[^ ]+ COPY (checkpoints|heads)/'
get() { awk -v k="$1" '$1 == k {print $2}' "$S"; }
put() { grep -v -F "$1 " "$S" > "$S.tmp"; echo "$1 $2" >> "$S.tmp"; mv "$S.tmp" "$S"; }
t0=$(date +%s); fail_since=""
while :; do
  got=""
  for bx in $BOXES; do   # name:user@host:port; the state key of cf-528e stays "box"
    nm=${bx%%:*}; hp=${bx#*:}; bh=${hp%:*}; bp=${hp##*:}; key=box; [ "$nm" = cf-528e ] || key=box_$nm
    out=$(timeout 90 ssh -n $O -p "$bp" "$bh" "cat /workspace/runner4/events.log 2> /dev/null; echo __END__" 2> /dev/null)
    if [[ "$out" == *__END__* ]]; then
      n0=$(get "$key"); n0=${n0:-0}
      lines=$(sed '/^__END__$/d' <<< "$out"); n=$(grep -c . <<< "$lines")
      if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" <<< "$lines" | grep -v -E "$skip" | sed "s/^/[$nm] /"); put "$key" "$n"; [ -n "$new" ] && { echo "$new"; got=1; }; fi
      [ "$nm" = cf-528e ] && fail_since=""
    elif [ "$nm" = cf-528e ]; then
      [ -z "$fail_since" ] && fail_since=$(date +%s)
      [ $(( $(date +%s) - fail_since )) -ge 600 ] && { echo "$(date -u +%FT%TZ) BOX UNREACHABLE: cf-528e, no ssh answer since $(date -u -d @"$fail_since" +%H:%M) UTC"; got=1; }
    fi
  done
  for f in "$W"/logs/events_elisa*.log; do
    [ -e "$f" ] || continue
    k=$(basename "$f"); n0=$(get "$k"); n0=${n0:-0}; n=$(grep -c . "$f")
    if [ "$n" -gt "$n0" ]; then new=$(tail -n +"$((n0 + 1))" "$f" | grep -v -E "$skip" | sed "s/^/[$k] /"); put "$k" "$n"; [ -n "$new" ] && { echo "$new"; got=1; }; fi
  done
  [ -n "$got" ] && exit 0
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then
    echo "$(date -u +%FT%TZ) no event in $((MAX / 60)) min; the box: $(timeout 60 ssh -n $O -p "$P" "$B" "grep heartbeat /workspace/runner4/jobs4.log | tail -n 1 | cut -c1-600" 2> /dev/null || echo unreachable)"
    exit 0
  fi
  sleep 60
done
