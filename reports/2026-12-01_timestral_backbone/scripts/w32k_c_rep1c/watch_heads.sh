#!/bin/bash
# cf#513, 2026-12-21 (runner 2, after the takeover): the waiter of the head phase of the elisa run (after the trainer, the
# file stop exists, thus watch_run.sh ends at once). It ends at the first event, or after MAX s (the heartbeat). The events:
# a new line "EVENT" of elisa_jobs.log (head start, head done, head failed, stop complete), a new line "exit code" of
# elisa_jobs.log (the end of a head try), a new line "OutOfMemoryError" or "Traceback" in a head log, a new line "SCORE FAILED"
# of score_loop.log, no elisa_jobs.sh process, a failed S3 pass, less than 8 GB free on /home. At the end it prints the event,
# the newest line of each head log, the newest score lines, GPU 0 and the S3 loop.
#   bash watch_heads.sh [MAX=3600]
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
J=$D/logs/elisa_jobs.log
MAX=${1:-3600}; end=$(( $(date +%s) + MAX ))
cnt() { local n; n=$(grep -c -E "$1" "$2" 2> /dev/null); echo "${n:-0}"; }
oom() { cat "$D"/logs/head_*k.log 2> /dev/null | grep -c -E "OutOfMemoryError|Traceback"; }
jobs_alive() { pgrep -f "bash elisa_jobs.sh" > /dev/null; }
e0=$(cnt "EVENT" "$J"); x0=$(cnt "exit code" "$J"); o0=$(oom); s0=$(cnt "SCORE FAILED" "$D/logs/score_loop.log")
f0=$(cnt "the pass failed|FAILED:" "$W/logs/s3_loop.log")
event="heartbeat after $MAX s"
while [ "$(date +%s)" -lt "$end" ]; do
  [ "$(cnt "EVENT" "$J")" -gt "$e0" ] && { event="JOBS: $(grep "EVENT" "$J" | tail -n 1)"; break; }
  [ "$(cnt "exit code" "$J")" -gt "$x0" ] && { event="HEAD TRY ENDED: $(grep "exit code" "$J" | tail -n 1)"; break; }
  [ "$(oom)" -gt "$o0" ] && { event="HEAD LOG ERROR: $(cat "$D"/logs/head_*k.log | grep -E "OutOfMemoryError|Traceback" | tail -n 1 | cut -c1-200)"; break; }
  [ "$(cnt "SCORE FAILED" "$D/logs/score_loop.log")" -gt "$s0" ] && { event="SCORE FAILED: $(grep "SCORE FAILED" "$D/logs/score_loop.log" | tail -n 1)"; break; }
  jobs_alive || { event="NO elisa_jobs.sh PROCESS: $(tail -n 1 "$J")"; break; }
  [ "$(cnt "the pass failed|FAILED:" "$W/logs/s3_loop.log")" -gt "$f0" ] && { event="S3 PASS FAILED: $(grep -E "the pass failed|FAILED:" "$W/logs/s3_loop.log" | tail -n 1)"; break; }
  [ "$(df --output=avail -B1G /home | tail -n 1 | tr -d ' ')" -lt 8 ] && { event="LOW DISK: $(df -h /home | awk 'NR==2{print $4}') free"; break; }
  sleep 30
done
echo "EVENT: $event"
echo "$(date -u +%FT%TZ) GPU 0: $(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader); /home free: $(df -h /home | awk 'NR==2{print $4}')"
for f in "$D"/logs/head_*k.log; do [ -e "$f" ] && echo "  $(basename "$f"): $(grep -E '^\[' "$f" | tail -n 1)"; done
echo "  jobs: $(tail -n 1 "$J" | cut -c1-200)"
grep -h "STOP " "$D/logs/score_loop.log" 2> /dev/null | tail -n 3 | sed 's/^/  score: /' | cut -c1-200
echo "  s3_loop: $(tail -n 1 "$W/logs/s3_loop.log" | cut -c1-160)"
