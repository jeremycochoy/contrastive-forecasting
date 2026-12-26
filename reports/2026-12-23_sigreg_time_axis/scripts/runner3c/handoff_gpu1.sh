#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md, "The go": the heads and the scores of run 3b at 10k, 20k and 40k finish on GPU 1 of cf-528d):
# the handoff of GPU 1 from the queue of run 3b to the queue of run 3c. No script of a run folder changes:
#   - The run-3c folder: start_box.sh writes logs/gpu1.job = "hold - - <PID of this script>". jobs_box.sh of run 3c thus sees
#     GPU 1 busy, and starts no job there while this script runs (one job at a time on each GPU, as in the brief of run 1).
#   - The run-3b folder: logs/gpu0.job = "hold - - <PID of a sleep>" (09:50 UTC), thus jobs_box.sh of run 3b starts no job on
#     GPU 0, where the trainer of run 3c runs.
# This script waits until run 3b has its 3 heads (heads/10k.done, 20k.done, 40k.done), an end file for each of its 9 scores
# (eval/<k>k/<label>_33e5df3d/end, k = 10, 20, 40), and no job on GPU 1 (no logs/gpu1.job). A failed head stops the wait with
# no handoff (the runner decides). Then it ends the sleep of the run-3b GPU-0 hold (the queue of run 3b then writes QUEUE END:
# no job can start), and ends. Its end frees GPU 1 for the queue of run 3c.
#   (on the box) setsid -f nohup bash handoff_gpu1.sh <run-3b folder> <PID of the run-3b GPU-0 hold> >> <log> 2>&1 < /dev/null
set -uo pipefail
R3B=${1:?}; HOLD=${2:?}
log() { echo "$(date -u +%FT%TZ) handoff_gpu1: $*"; }
log "start: wait for the end of the GPU-1 jobs of $(basename "$R3B") (3 heads, 9 scores); then end the GPU-0 hold $HOLD of run 3b"
while :; do
  heads=$(ls "$R3B"/heads/10k.done "$R3B"/heads/20k.done "$R3B"/heads/40k.done 2> /dev/null | wc -l)
  ends=$(ls "$R3B"/eval/10k/*_33e5df3d/end "$R3B"/eval/20k/*_33e5df3d/end "$R3B"/eval/40k/*_33e5df3d/end 2> /dev/null | wc -l)
  if grep -q -E 'HEAD FAILED (10|20|40)k' "$R3B/logs/events.log" 2> /dev/null; then
    log "STOP: a head of run 3b failed ($(grep -h -E 'HEAD FAILED' "$R3B/logs/events.log" | tail -n 1 | cut -c1-160)); no handoff"; exit 1
  fi
  if [ "$heads" = 3 ] && [ "$ends" = 9 ] && [ ! -s "$R3B/logs/gpu1.job" ]; then
    log "run 3b: 3 heads, 9 score ends ($(cat "$R3B"/eval/{10,20,40}k/*_33e5df3d/end 2> /dev/null | sort | uniq -c | paste -sd' ')), GPU 1 free"
    break
  fi
  sleep 60
done
kill "$HOLD" 2> /dev/null && log "the GPU-0 hold $HOLD of run 3b ended" || log "the GPU-0 hold $HOLD of run 3b: no process"
log "end: GPU 1 goes to the queue of run 3c"
