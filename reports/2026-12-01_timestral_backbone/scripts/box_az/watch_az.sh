#!/bin/bash
# cf#513, 2026-12-22: watch_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): watch_aw.sh of box_aw for cf-513az, v2 with the stop rule of the orchestrator for the
# ablation rows (about 15:0x UTC): "a slow rise of the loss gives a message only, with no automatic stop. A row must reach 80k with its
# heads, because a drift after the removal of a part is part of the result. The automatic stops stay for NaN, inf and EMERGENCY. If a
# row passes +25 % over its lowest 1k block, send me one line with its loss terms." Each 5 min, for each run of RUNS:
#   - watch_b.py on the elisa copy of the losses CSV: an ALARM of a NaN or an inf -> an event line and box/stop_next_save.sh (the
#     trainer stops right after its next save); the ALARM "the loss grows" -> an event line only (no stop);
#   - loss_up_az.py: each new step of +25 % (the mean of the last full 1k block over the lowest full 1k block) -> the event LOSS UP with
#     the loss terms (the runner sends it to the orchestrator);
#   - an EMERGENCY save on the box (train.py saves one at a NaN loss) -> an event line and the stop after the next save;
#   - a new start of supervise.sh, the end of the trainer -> an event line.
# Each event goes once to logs/events.log (the key file logs/events_seen.txt). It ends at the end of all trainers of RUNS.
#   RUNS="<run> <run> ..." setsid -f nohup bash watch_az.sh >> logs/watch_az_<row>.log 2>&1 < /dev/null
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
log "start (v2: a loss rise gives a message only): $RUNS"
while :; do
  n_end=0
  for R in $RUNS; do
    for f in $(ls "$CF/$R"/checkpoints/"$R"*_losses.csv 2> /dev/null); do
      out=$(python3 "$CF/scratch_b256/watch_b.py" "$f" 2>&1)
      log "$(basename "$f"): $(head -n 1 <<< "$out")"
      while read -r line; do
        [ -n "$line" ] || continue
        KEY="RUN $R $(cut -d' ' -f1-4 <<< "$line")"
        case $line in
          *"NaN or inf"*) KEY=$KEY ev "RUN $R $line ($(basename "$f"))" && stop_run "$R" "$line" ;;
          *) KEY=$KEY ev "RUN $R NOTE (no stop, the rule of the orchestrator): ${line#ALARM: } ($(basename "$f"))" ;;
        esac
      done < <(grep "^ALARM" <<< "$out")
      up=$(python3 "$W/loss_up_az.py" "$f" 2>&1 | tail -n 1)
      lv=$(sed -nE 's/^LEVEL ([0-9]+) .*/\1/p' <<< "$up"); old=$(cat "$L/loss_up_$R.level" 2> /dev/null || echo 0)
      if [ -n "$lv" ] && [ "$lv" -gt "$old" ] 2> /dev/null; then
        echo "$lv" > "$L/loss_up_$R.level"
        KEY="RUN $R LOSS UP $lv" ev "LOSS UP $R (+$((25 * lv)) % or more, no stop): ${up#LEVEL * }"
      fi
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
