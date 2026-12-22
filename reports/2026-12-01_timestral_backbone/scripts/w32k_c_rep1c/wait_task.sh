#!/bin/bash
# cf#513, 2026-12-21 (runner 2): the foreground wait of the runner (a tool call can wait at most 10 min). It ends when the
# output file of the background waiter (watch_run.sh or watch_heads.sh) is not empty, or after MAX s. Then it prints the
# time and the output.
#   bash wait_task.sh <output file of the background task> [MAX=590]
O=${1:?}; MAX=${2:-590}; end=$(( $(date +%s) + MAX ))
until [ -s "$O" ] || [ "$(date +%s)" -ge "$end" ]; do sleep 15; done
echo "$(date -u +%T) $([ -s "$O" ] && echo "the waiter ended:" || echo "the waiter runs")"
[ -s "$O" ] && cut -c1-220 "$O"
true
