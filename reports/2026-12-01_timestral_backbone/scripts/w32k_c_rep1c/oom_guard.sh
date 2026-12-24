#!/bin/bash
# cf#513, 2026-12-20: the order of the orchestrator for start 2 ("If the trainer runs out of memory again, stop it and tell
# me"). Each 5 s it reads train.log of the elisa run. At a line "OutOfMemoryError", it writes the file stop of the run folder
# (supervise.sh then starts no trainer: it reads the file after the end of the trainer and before each start), prints one
# line and ends. It also ends when the file stop exists for another cause.
#   setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
echo "$(date -u +%FT%TZ) oom_guard: start"
while true; do
  if grep -q "OutOfMemoryError" "$D/logs/train.log" 2> /dev/null; then
    touch "$D/stop"
    echo "$(date -u +%FT%TZ) oom_guard: OUT OF MEMORY in train.log: stop file written, no new start"
    exit 1
  fi
  [ -e "$D/stop" ] && { echo "$(date -u +%FT%TZ) oom_guard: the file stop exists (another cause): end"; exit 0; }
  sleep 5
done
