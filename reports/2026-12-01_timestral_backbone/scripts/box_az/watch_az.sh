#!/bin/bash
# cf#513, 2026-12-22: watch_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22: watch_aw.sh of box_aw for cf-513az (run_ablation_brief.md, the same stop rule: "a NaN or an inf in the loss, or a loss that grows with no end: tell me and stop that trainer right after its next save"): only the box, the port and the folder change.
# cf#513, 2026-12-22: watch_av.sh of box_av for cf-513aw ([SC64] and [SC128b], run_box_aw_blue_small_brief.md: the same stop rule): only the box, the port and the folder change. The text of watch_av.sh: watch_as.sh of box_as. The text of watch_as.sh: watch_ar.sh of box_ar. The text
# of watch_aq.sh: watch_ap.sh for cf-513aq (the fb32 run, the same stop rule). The watch of the trainers, each 5 min:
# watch_b.py on the elisa copy of the losses CSV (a NaN or an inf; a loss that grows with no end), an EMERGENCY save on
# the box (train.py saves one at a NaN loss: supervise.sh then starts no trainer), and the starts of supervise.sh. Each
# new ALARM line, EMERGENCY save and new start goes to logs/events.log once. The stop rule of run_w32k_ramp_brief.md: at
# an ALARM (or an EMERGENCY save) it starts box/stop_next_save.sh in the run folder (the trainer stops right after its
# next save). It ends at the end of all trainers (supervise.log: "stop file, end" or another end).
#   RUNS="<run> <run> ..." setsid -f nohup bash watch_az.sh >> logs/watch_az.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; H=/workspace/cf513
RUNS="${RUNS:?}"; N=$(wc -w <<< "$RUNS"); B=root@173.33.226.238; P=22789
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) watch_az: $*"; }
ev() {  # [KEY=<dedup key>] ev <text>: one event line for each key (default: the text)
  local key="${KEY:-$*}"
  grep -q -x -F -- "$key" "$L/events_seen.txt" 2> /dev/null && return 1
  echo "$key" >> "$L/events_seen.txt"; echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"
}
stop_run() {  # run reason: the trainer stops right after its next save (once)
  [ -e "$L/stop_next_save_$1" ] && return
  touch "$L/stop_next_save_$1"
  scp -q -P "$P" $O "$W/box/stop_next_save.sh" "$B:$H/$1/stop_next_save.sh" \
    && xa "cd $H/$1 && setsid -f nohup bash stop_next_save.sh '$2' >> logs/stop_next_save.log 2>&1 < /dev/null" \
    && ev "RUN $1: STOP RULE: the trainer stops right after its next save (box/stop_next_save.sh): $2"
}
log "start: $RUNS"
while :; do
  n_end=0
  for R in $RUNS; do
    for f in $(ls "$CF/$R"/checkpoints/"$R"*_losses.csv 2> /dev/null); do
      out=$(python3 "$CF/scratch_b256/watch_b.py" "$f" 2>&1)
      log "$(basename "$f"): $(head -n 1 <<< "$out")"
      while read -r line; do
        [ -n "$line" ] || continue
        KEY="RUN $R $(cut -d' ' -f1-4 <<< "$line")"
        KEY=$KEY ev "RUN $R $line ($(basename "$f"))" && stop_run "$R" "$line"
      done < <(grep "^ALARM" <<< "$out")
    done
    box=$(xa "ls $H/$R/checkpoints/ 2> /dev/null | grep -c EMERGENCY; grep -c 'start [0-9]* of' $H/$R/logs/supervise.log 2> /dev/null; grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $H/$R/logs/supervise.log 2> /dev/null" | paste -sd' ')
    read -r emerg starts ended <<< "$box"
    [ "${emerg:-0}" -gt 0 ] 2> /dev/null && ev "RUN $R ALARM: an EMERGENCY save on the box (a NaN loss)" && stop_run "$R" "an EMERGENCY save"
    [ "${starts:-1}" -gt 1 ] 2> /dev/null && ev "RUN $R: supervise.sh start $starts ($(xa "grep 'start [0-9]* of' $H/$R/logs/supervise.log | tail -n 1 | cut -c1-200"))"
    [ "${ended:-0}" -gt 0 ] 2> /dev/null && { ev "RUN $R: the trainer ended ($(xa "tail -n 2 $H/$R/logs/supervise.log | paste -sd'|' | cut -c1-200"))"; n_end=$((n_end + 1)); }
  done
  [ "$n_end" = "$N" ] && { log "end"; exit 0; }
  sleep 300
done
