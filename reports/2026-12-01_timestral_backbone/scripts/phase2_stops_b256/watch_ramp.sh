#!/bin/bash
# cf#513, 2026-12-16: the watch of the trainers of the 2 runs with the EMA ramp (watch_b.sh for 2 runs), each 10 min: watch_b.py on the elisa copy of the losses CSV (a NaN
# or an inf, a loss that grows with no end), an EMERGENCY save on the box (train.py saves one at a NaN loss: supervise.sh
# starts no trainer after it), and the starts of supervise.sh. Each new ALARM line, each EMERGENCY save and each new
# start goes to logs/events.log once. It ends at the end of the 2 trainers (supervise.log "stop file, end").
#   setsid -f nohup bash watch_ramp.sh >> logs/watch_ramp.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513
RUNS="timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"
AJ=root@154.7.90.1; AJP=41198
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$AJP" "$AJ" "$@"; }
log() { echo "$(date -u +%FT%TZ) watch_ramp: $*"; }
ev() { grep -q -F -- "$*" "$L/events_seen.txt" 2> /dev/null && return; echo "$*" >> "$L/events_seen.txt"; echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start"
while :; do
  n_end=0
  for B in $RUNS; do
    R=$H/$B
    for f in $(ls "$CF/$B"/checkpoints/"$B"*_losses.csv 2> /dev/null); do
      out=$(python3 "$W/watch_b.py" "$f" 2>&1)
      log "$(basename "$f"): $(head -n 1 <<< "$out")"
      grep "^ALARM" <<< "$out" | while read -r line; do ev "RUN $B $line ($(basename "$f"))"; done
    done
    box=$(xa "ls $R/checkpoints/ | grep -c EMERGENCY; grep -c 'start [0-9]* of' $R/logs/supervise.log; grep -c 'stop file, end' $R/logs/supervise.log" | paste -sd' ')
    read -r emerg starts ended <<< "$box"
    [ "${emerg:-0}" -gt 0 ] 2> /dev/null && ev "RUN $B ALARM: an EMERGENCY save on the box"
    [ "${starts:-1}" -gt 1 ] 2> /dev/null && ev "RUN $B: supervise.sh start $starts ($(xa "grep 'start [0-9]* of' $R/logs/supervise.log | tail -n 1 | cut -c1-200"))"
    [ "${ended:-0}" -gt 0 ] 2> /dev/null && { ev "RUN $B: the trainer ended ($(xa "tail -n 2 $R/logs/supervise.log | paste -sd'|' | cut -c1-200"))"; n_end=$((n_end + 1)); }
  done
  [ "$n_end" = 2 ] && { log "end"; exit 0; }
  sleep 600
done
