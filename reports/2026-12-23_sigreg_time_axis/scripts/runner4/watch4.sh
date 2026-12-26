#!/bin/bash
# cf#528 4 runs: the watcher of the runner (the Monitor tool of Claude Code). Each 60 s it prints the new lines of the box events
# (/workspace/runner4/events.log of jobs4.py) and of the elisa event logs of this folder (start4.sh, pull4.sh), but the lines of
# the job starts and of the good copies (HEAD START, SCORE START, COPY <file>: the logs keep them). After 10 min of failed ssh:
# one line BOX UNREACHABLE; one line BOX REACHABLE when it comes back. State in logs/watch4.state (a new start prints no old line).
#   bash watch4.sh
B=root@76.71.90.228; P=40325; W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
S=$W/logs/watch4.state; touch "$S"
skip='\] (HEAD START|SCORE START) | EVENT COPY [^P]|^[^ ]+ COPY (checkpoints|heads)/'
get() { awk -v k="$1" '$1 == k {print $2}' "$S"; }
put() { grep -v -F "$1 " "$S" > "$S.tmp"; echo "$1 $2" >> "$S.tmp"; mv "$S.tmp" "$S"; }
fail_since=""; warned=""
while true; do
  out=$(timeout 90 ssh -n $O -p "$P" "$B" "cat /workspace/runner4/events.log 2> /dev/null; echo __END__" 2> /dev/null)
  if [[ "$out" == *__END__* ]]; then
    n0=$(get box); n0=${n0:-0}
    lines=$(sed '/^__END__$/d' <<< "$out"); n=$(grep -c . <<< "$lines")
    [ "$n" -gt "$n0" ] && { tail -n +"$((n0 + 1))" <<< "$lines" | grep -v -E "$skip"; put box "$n"; }
    [ -n "$warned" ] && echo "$(date -u +%FT%TZ) BOX REACHABLE again (unreachable from $(date -u -d @"$fail_since" +%H:%M) UTC)"
    fail_since=""; warned=""
  else
    [ -z "$fail_since" ] && fail_since=$(date +%s)
    if [ -z "$warned" ] && [ $(( $(date +%s) - fail_since )) -ge 600 ]; then
      echo "$(date -u +%FT%TZ) BOX UNREACHABLE: no ssh answer since $(date -u -d @"$fail_since" +%H:%M) UTC"; warned=1
    fi
  fi
  for f in "$W"/logs/events_elisa*.log; do
    [ -e "$f" ] || continue
    k=$(basename "$f"); n0=$(get "$k"); n0=${n0:-0}; n=$(grep -c . "$f")
    [ "$n" -gt "$n0" ] && { tail -n +"$((n0 + 1))" "$f" | grep -v -E "$skip" | sed "s/^/[$k] /"; put "$k" "$n"; }
  done
  sleep 60
done
