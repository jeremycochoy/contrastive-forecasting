#!/bin/bash
# cf#513, 2026-12-16: the watch of the trainer of Task B, each 10 min: watch_b.py on the elisa copy of the losses CSV (a NaN
# or an inf, a loss that grows with no end), an EMERGENCY save on the box (train.py saves one at a NaN loss: supervise.sh
# starts no trainer after it), and the starts of supervise.sh. Each new ALARM line, each EMERGENCY save and each new
# start goes to logs/events.log once. It ends at the end of the trainer (supervise.log "stop file, end").
#   setsid -f nohup bash watch_b.sh >> logs/watch_b.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513
B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k; R=$H/$B
AJ=root@154.7.90.1; AJP=41198
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$AJP" "$AJ" "$@"; }
log() { echo "$(date -u +%FT%TZ) watch_b: $*"; }
ev() { grep -q -F -- "$*" "$L/events_seen.txt" 2> /dev/null && return; echo "$*" >> "$L/events_seen.txt"; echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start"
while :; do
  csvs=$(ls "$CF/$B"/checkpoints/"$B"*_losses.csv 2> /dev/null)
  for f in $csvs; do
    out=$(python3 "$W/watch_b.py" "$f" 2>&1)
    log "$(basename "$f"): $(head -n 1 <<< "$out")"
    grep "^ALARM" <<< "$out" | while read -r line; do ev "TASK B $line ($(basename "$f"))"; done
  done
  box=$(xa "ls $R/checkpoints/ | grep -c EMERGENCY; grep -c 'start [0-9]* of' $R/logs/supervise.log; grep -c 'stop file, end' $R/logs/supervise.log" | paste -sd' ')
  read -r emerg starts ended <<< "$box"
  [ "${emerg:-0}" -gt 0 ] 2> /dev/null && ev "TASK B ALARM: an EMERGENCY save on the box ($(xa "ls $R/checkpoints/ | grep EMERGENCY | paste -sd' '"))"
  [ "${starts:-1}" -gt 1 ] 2> /dev/null && ev "TASK B: supervise.sh start $starts ($(xa "grep 'start [0-9]* of' $R/logs/supervise.log | tail -n 1 | cut -c1-200"))"
  [ "${ended:-0}" -gt 0 ] 2> /dev/null && { ev "TASK B: the trainer ended ($(xa "tail -n 2 $R/logs/supervise.log | paste -sd'|' | cut -c1-200"))"; log "end"; exit 0; }
  sleep 600
done
