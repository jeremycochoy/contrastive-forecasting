#!/bin/bash
# cf#513, 2026-12-25 (the move of the trainer and the scores to cf-513bm at 35k): stop_watch_bk.sh for cf-513bm: only the box and the port change. The text of stop_watch_bk.sh: the watch of the stops, the disk and the credit of cf-513bk, each 2 min, for the events
# of the brief (the runner sends one line to the orchestrator at each one). Each event goes to logs/events.log once (logs/events_seen.txt).
#   - logs/stops_gpu1.log of the box: HEAD START <k>k; at step 300 of the head, HEAD RATE <k>k (head_rate.py: the rate and the peak);
#     HEAD END, HEAD FAILED, a failed score; STOP COMPLETE <k>k with the 3 scores (GM-MASE / GM-CRPS of the score files of the box);
#   - MEANS <k>k at 5k, 10k and 20k (means_bk.py on the elisa copy of the losses CSV of the puller);
#   - DISK UNDER <n> GB: the free disk of /workspace of the box under 15 GB (then under 10 and 5 GB);
#   - CREDIT UNDER <n> USD: the vast credit (vastrun-balance) each 10 min in logs/credit.log, under 25 USD (then each 5 USD lower).
# One status line each loop (logs/stop_watch_bk.log): the step and the rate of the trainer, the head step, the GPUs, the free disk. The file
# STOP_WATCH ends it.
#   setsid -f nohup bash stop_watch_bm.sh >> logs/stop_watch_bm.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN
B=root@199.126.134.31; P=46920
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-60}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) stop_watch_bm: $*"; }
ev() {  # [KEY=<key>] ev <text>: one event line for each key (default: the text)
  local key="${KEY:-$*}"
  grep -q -x -F -- "$key" "$L/events_seen.txt" 2> /dev/null && return 1
  echo "$key" >> "$L/events_seen.txt"; echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"
}
disk_next=15; credit_next=25; loop=0
log "start: $RUN"
while [ ! -e "$W/STOP_WATCH" ]; do
  # the stops of GPU 1
  sl=$(x "cat $R/logs/stops_gpu1.log 2> /dev/null")
  while read -r line; do
    case $line in
      *"HEAD START "*) k=$(sed -nE 's/.*HEAD START ([0-9]+)k.*/\1/p' <<< "$line"); KEY="HEAD START $k" ev "HEAD START $RUN ${k}k on cf-513bm GPU 1: $(cut -d' ' -f2- <<< "$line" | cut -c1-300)" ;;
      *"HEAD END "*|*"HEAD FAILED "*) KEY="$(sed -E 's/^[^ ]+ //' <<< "$line" | cut -c1-80)" ev "$(sed -E 's/^[^ ]+ stops \(GPU [0-9]+\): //' <<< "$line" | cut -c1-300) ($RUN)" ;;
      *"SCORE END "*) grep -q -E ': ok( \(|$)' <<< "$line" || KEY="$(cut -c22-120 <<< "$line")" ev "SCORE FAILED $RUN: $(cut -c1-300 <<< "$line")" ;;
      *"STOP COMPLETE "*)
        k=$(sed -nE 's/.*STOP COMPLETE ([0-9]+)k.*/\1/p' <<< "$line")
        if ! grep -q -x -F "STOP COMPLETE $k" "$L/events_seen.txt" 2> /dev/null; then
          sc=$(x "cd $R/results && for l in ts ts_c8192 ts_c1024; do f=\$(ls score_*_${k}k_\${l}_756450d0.txt 2> /dev/null | head -n 1); echo \"\$l \$(grep -E '^GM-(MASE|CRPS)' \$f 2> /dev/null | sed -E 's/.*: //' | paste -sd/)\"; done" | paste -sd';')
          KEY="STOP COMPLETE $k" ev "STOP COMPLETE $RUN ${k}k: GM-MASE/GM-CRPS $sc"
        fi ;;
    esac
  done <<< "$sl"
  for k in $(sed -nE 's/.*HEAD START ([0-9]+)k.*/\1/p' <<< "$sl"); do
    grep -q -x -F "HEAD RATE $k" "$L/events_seen.txt" 2> /dev/null && continue
    n=$(x "tail -n 1 $R/logs/head${k}_rows.tsv 2> /dev/null | cut -d' ' -f2")
    if [ "${n:-0}" -ge 400 ] 2> /dev/null; then
      mkdir -p "$L/head_$k"; scp -q -P "$P" $O "$B:$R/logs/head${k}_rows.tsv" "$B:$R/logs/head${k}_gpu.csv" "$L/head_$k/" 2> /dev/null
      hr=$(python3 "$W/head_rate.py" "$L/head_$k/head${k}_rows.tsv" "$L/head_$k/head${k}_gpu.csv" 2>&1 | paste -sd';')
      rate=$(sed -nE 's/^rate near step 300: ([0-9.]+) steps.*/\1/p' <<< "$(tr ';' '\n' <<< "$hr")")
      eta=$( [ -n "$rate" ] && python3 -c "print(f'the 15k head ends in about {15000 / $rate / 3600:.1f} h')" )
      KEY="HEAD RATE $k" ev "HEAD RATE $RUN ${k}k on cf-513bm GPU 1: $hr; $eta"
    fi
  done
  # the means before 5k, 10k and 20k
  for k in 5 10 20; do
    grep -q -x -F "MEANS $k" "$L/events_seen.txt" 2> /dev/null && continue
    out=$(python3 "$W/means_bk.py" "$k" 2>&1) && KEY="MEANS $k" ev "MEANS $RUN $out"
  done
  # the disk and the credit
  free=$(x "df -BG --output=avail /workspace | tail -n 1 | tr -dc 0-9")
  if [ -n "$free" ] && [ "$free" -lt "$disk_next" ] 2> /dev/null; then ev "DISK UNDER $disk_next GB on cf-513bm: $free GB free on /workspace"; disk_next=$(( disk_next - 5 )); fi
  if [ $(( loop % 5 )) = 0 ]; then
    c=$(cd /home/jupyter && timeout 60 vastrun-balance 2>&1 | sed -n 's/^Credit: *\$\([0-9.]*\).*/\1/p' | head -n 1)
    echo "$(date -u +%FT%TZ) ${c:-none}" >> "$L/credit.log"
    if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $credit_next else 1)"; then ev "CREDIT UNDER $credit_next USD: $c USD"; credit_next=$(( credit_next - 5 )); fi
  fi
  st=$(x "t=\$(grep -E '^\[ *[0-9]+\]' $R/logs/train.log 2> /dev/null | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].* ([0-9.]+) steps\/s.*/\1 at \2/'); h=''; for f in $R/logs/head_*k.log; do [ -f \$f ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$f) )) -lt 900 ] && h=\"\$h head \$(basename \$f .log | cut -c6-) \$(grep -E '^\[ *[0-9]+\]' \$f | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].* ([0-9.]+) steps\/s.*/\1 at \2/')\"; done; echo \"trainer \$t\$h; GPUs \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | paste -sd' ' | tr ',' '/')\"" 2> /dev/null)
  log "status: ${st:-no answer}; disk ${free:-?} GB free; credit $(tail -n 1 "$L/credit.log" 2> /dev/null | cut -d' ' -f2)"
  # the data wait of the trainer (the order of the orchestrator of about 23:10 UTC): a window of 10 min before the 10k head (from step
  # 5,500), and one 10 min after the start of the 10k head (data_wait_bk.sh writes the events)
  step=$(sed -nE 's/^trainer ([0-9]+) at.*/\1/p' <<< "${st:-}")
  if [ "${step:-0}" -ge 5500 ] 2> /dev/null && ! grep -q -x -F "HEAD START 10" "$L/events_seen.txt" 2> /dev/null \
     && ! grep -q -x -F "DATA WAIT before" "$L/events_seen.txt" 2> /dev/null; then
    echo "DATA WAIT before" >> "$L/events_seen.txt"; setsid -f nohup bash "$W/data_wait_bk.sh" before 600 >> "$L/data_wait_bk.log" 2>&1 < /dev/null
  fi
  h10=$(sed -nE 's/^([0-9TZ:-]+) stops \(GPU 1\): HEAD START 10k.*/\1/p' <<< "$sl" | head -n 1)
  if [ -n "$h10" ] && [ $(( $(date +%s) - $(date -d "$h10" +%s) )) -ge 600 ] && ! grep -q -x -F "DATA WAIT during" "$L/events_seen.txt" 2> /dev/null; then
    echo "DATA WAIT during" >> "$L/events_seen.txt"; setsid -f nohup bash "$W/data_wait_bk.sh" during 600 >> "$L/data_wait_bk.log" 2>&1 < /dev/null
  fi
  # the peak of the first score (the order of the orchestrator: a score beside the trainer on GPU 0 only if it fits)
  fs=$(grep -m 1 -E "SCORE END [0-9]+k ts: ok" <<< "$sl")
  [ -n "$fs" ] && KEY="FIRST SCORE PEAK" ev "FIRST SCORE PEAK $RUN: $(sed -E 's/^[^ ]+ stops \(GPU [0-9]+\): //' <<< "$fs")"
  loop=$(( loop + 1 ))
  sleep 120
done
log "STOP_WATCH: end"
