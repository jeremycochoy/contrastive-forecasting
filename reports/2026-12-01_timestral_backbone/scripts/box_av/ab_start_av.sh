#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 20:25 UTC): the start of an ablation row on the GPU of a trainer of cf-513av
# at the 80k end of that trainer: "Row 6: when [F] reaches 80k on GPU 0 (near 01:20 UTC), start ..._ab06_gru on GPU 0 [...] Row 10: when
# [F+Lrep] reaches 80k on GPU 1 (near 03:27), start ..._ab10_dropout01". In order:
#   1. wait for the 80k end of the trainer before: stop_at.sh wrote the file stop after the 80k save (logs/stop_at.log on the box) and
#      supervise.sh ended ("stop file, end"). Another end (an EMERGENCY save, all starts used, a stop before 80k): the event ROW START
#      HOLD and no start (the runner tells the orchestrator);
#   2. the claim of the row in ablation_claims/: owner.txt "cf-513av <GPU> <UTC time>";
#   3. logs/GO_<row> and start_av.sh <row> <GPU> (the run folder to the box, the GPU free, supervise.sh, stop_at.sh, oom_guard.sh,
#      the elisa puller, the first 600 steps, the 1k check; the events TRAINER START and FIRST SAVE CHECK);
#   4. the Tonk booking of the GPU: the job and the PID of the new trainer.
#   setsid -f nohup bash ab_start_av.sh <row run> <GPU> <trainer run before> <Tonk booking id> >> logs/ab_start_<row>.log 2>&1 < /dev/null
set -uo pipefail
ROW=${1:?}; G=${2:?}; PREV=${3:?}; BOOK=${4:?}
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; B=root@70.78.140.110; P=37502
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) ab_start ${ROW##*_ab}: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for the 80k end of $PREV on GPU $G"
while :; do
  sup=$(xa "grep -E 'stop file, end|EMERGENCY save|starts used, end' $H/$PREV/logs/supervise.log 2> /dev/null | tail -n 1")
  if [ -n "$sup" ]; then
    k80=$(xa "grep -c -E '_80k.pth and its optimizer file load .*stop file written' $H/$PREV/logs/stop_at.log 2> /dev/null")
    if grep -q "stop file, end" <<< "$sup" && [ "${k80:-0}" -ge 1 ] 2> /dev/null; then log "the 80k end of $PREV: $sup"; break; fi
    ev "ROW START HOLD ${ROW##*_ab} on GPU $G: $PREV ended before its 80k stop ($sup): no start"; exit 2
  fi
  sleep 60
done
sleep 30
echo "cf-513av $G $(date -u +%FT%TZ)" > "$CF/ablation_claims/$ROW/owner.txt"
echo "$(date -u +%FT%TZ) GO: the order of the orchestrator (about 20:25 UTC): the row starts on GPU $G at the 80k end of $PREV; args_check_ab_av.py PASS, smoke test PASS" > "$L/GO_$ROW"
bash "$W/start_av.sh" "$ROW" "$G" >> "$L/start_$ROW.log" 2>&1 &
st=$!
pid=""; for i in $(seq 1 60); do pid=$(xa "cat $H/$ROW/trainer.pid 2> /dev/null"); [ -n "$pid" ] && break; sleep 15; done
if [ -n "$pid" ]; then
  timeout 120 tonk assert gpu-booking "$BOOK" --state running --pids "$pid" --job "cf#513: the trainer of row ${ROW##*_ab} of the L_align ablation ($ROW, the order of the orchestrator of about 20:25 UTC), then heads and scores" > /dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) Tonk: GPU $G = the trainer of row ${ROW##*_ab} ($pid)" >> "$W/tonk_bookings.txt"
  log "the trainer PID $pid; Tonk booking $BOOK updated"
fi
wait "$st"
log "end (start_av.sh ended: $(tail -n 1 "$L/start_$ROW.log" | cut -c1-160))"
