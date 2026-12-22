#!/bin/bash
# cf#513, 2026-12-20: the waiter of the elisa run between 2 heartbeats. It ends at the first event, or after MAX s (the
# heartbeat). The events: a new numbered save, no trainer process for 3 min (supervise.sh restarts a trainer 60 s after its
# end), an EMERGENCY save, an out of memory line, the file stop, a failed S3 pass, less than 8 GB free on /home, a new line of
# elisa_jobs.log with EVENT. At the end it prints the event and status.sh.
#   bash watch_run.sh [MAX=3600]
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
MAX=${1:-3600}; end=$(( $(date +%s) + MAX ))
saves() { ls "$D"/checkpoints/ 2> /dev/null | grep -c -E "_[0-9]+k_optimizer\.pth$"; }
s0=$(saves); f0=$(grep -c -E "the pass failed|FAILED:" "$W/logs/s3_loop.log" 2> /dev/null); j0=$(grep -c "EVENT" "$D/logs/elisa_jobs.log" 2> /dev/null)
dead=0; event="heartbeat after $MAX s"
while [ "$(date +%s)" -lt "$end" ]; do
  [ "$(saves)" -gt "$s0" ] && { sleep 40; event="NEW SAVE: $(ls -t "$D"/checkpoints/*k_optimizer.pth | head -n 1 | xargs basename)"; break; }
  ls "$D"/checkpoints/*EMERGENCY* > /dev/null 2>&1 && { event="EMERGENCY SAVE"; break; }
  grep -q "OutOfMemoryError" "$D/logs/train.log" 2> /dev/null && { event="OUT OF MEMORY"; break; }
  [ -e "$D/stop" ] && { event="STOP FILE"; break; }
  [ "$(grep -c -E "the pass failed|FAILED:" "$W/logs/s3_loop.log" 2> /dev/null)" -gt "$f0" ] && { event="S3 PASS FAILED: $(grep -E "the pass failed|FAILED:" "$W/logs/s3_loop.log" | tail -n 1)"; break; }
  [ "$(df --output=avail -B1G /home | tail -n 1 | tr -d ' ')" -lt 8 ] && { event="LOW DISK: $(df -h /home | awk 'NR==2{print $4}') free"; break; }
  [ "$(grep -c "EVENT" "$D/logs/elisa_jobs.log" 2> /dev/null)" -gt "$j0" ] && { event="JOBS: $(grep "EVENT" "$D/logs/elisa_jobs.log" | tail -n 1)"; break; }
  p=$(cat "$D/trainer.pid" 2> /dev/null)
  if [ -n "$p" ] && kill -0 "$p" 2> /dev/null; then dead=0; else dead=$((dead + 1)); fi
  [ "$dead" -ge 6 ] && { event="NO TRAINER PROCESS for 3 min: $(tail -n 2 "$D/logs/supervise.log" | tr '\n' ' ')"; break; }
  sleep 30
done
echo "EVENT: $event"
bash "$W/status.sh"
