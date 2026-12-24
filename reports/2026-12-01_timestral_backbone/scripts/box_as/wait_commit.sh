#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): wait for a new commit of code on the branch (a commit after a083bf03 that changes
# a file outside reports/ and experiments/), or for a new key line of logs/events.log after line N, or MAX s. It prints the reason.
#   bash wait_commit.sh <N> [MAX]
N=${1:?}; MAX=${2:-600}; t0=$(date +%s); REPO=/home/jupyter/contrastive-forecasting; BR=feature/contrastive-forecasting-513-sigrege01
E=/home/jupyter/cf_runs/cf-513/runner/box_as/logs/events.log
KEY='COPY DONE|COPY CHECK|GPU TESTS|TRAINER START|FAIL|OOM|ALARM|ABORT|CREDIT UNDER'
while :; do
  git -C "$REPO" fetch -q origin "$BR" 2> /dev/null
  c=$(git -C "$REPO" log --format='%h %s' a083bf03..FETCH_HEAD -- . ':!reports' ':!experiments' 2> /dev/null | head -n 3)
  [ -n "$c" ] && { echo "COMMIT: $c" | cut -c1-300; exit 0; }
  n=$(wc -l < "$E" 2> /dev/null || echo 0)
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -qE "$KEY"; then echo "EVENT:"; tail -n +"$((N + 1))" "$E"; echo "LINES $n"; exit 0; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && { echo "TIMEOUT $MAX s; LINES $n"; exit 0; }
  sleep 30
done
