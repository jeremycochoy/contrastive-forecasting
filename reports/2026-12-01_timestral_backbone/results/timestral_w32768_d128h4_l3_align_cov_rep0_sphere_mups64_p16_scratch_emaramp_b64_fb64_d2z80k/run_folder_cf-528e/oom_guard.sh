#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md, cf-513ar): oom_guard.sh of w32k_c_rep1c for a run folder on the box. The brief: "If a
# trainer does not fit in 32 GB, stop and tell me at once. Do not change the batch, the window or any flag." Each 5 s it reads
# logs/train.log of its run folder. At a line with "out of memory" (any case), it writes the file stop (supervise.sh then starts
# no trainer: it reads the file after the end of the trainer and before each start), prints one line and ends. It also ends
# when the file stop exists for another cause (stop_at.sh at 80k, the stop rule).
#   cd <run folder> && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "$(date -u +%FT%TZ) oom_guard: start ($D)"
while true; do
  if grep -q -i "out of memory" "$D/logs/train.log" 2> /dev/null; then
    touch "$D/stop"
    echo "$(date -u +%FT%TZ) oom_guard: OUT OF MEMORY in train.log: stop file written, no new start"
    exit 1
  fi
  [ -e "$D/stop" ] && { echo "$(date -u +%FT%TZ) oom_guard: the file stop exists (another cause): end"; exit 0; }
  sleep 5
done
