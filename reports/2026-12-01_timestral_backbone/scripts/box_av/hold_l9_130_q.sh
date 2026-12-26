#!/bin/bash
# cf#513, 2026-12-23 22:4x UTC: the GRU 80k scores first in the queue (the user: the paper v2 waits only for the GRU 80k point). The
# [L9] 130k head ends near 01:10 UTC, before the GRU 80k head on cf-513bi (near 01:19), so a free queue runner would take [L9] 130k
# first. Its queue line waits as "#HOLD ..." until a box claims the GRU 80k item (logs/claims/scoreq_<GRU>_80k_ts_c8192_ts_c1024),
# or until 03:00 UTC. Then the "#HOLD " goes (an event).
#   setsid -f nohup bash hold_l9_130_q.sh >> logs/hold_l9_130_q.log 2>&1 < /dev/null
set -uo pipefail
L=/home/jupyter/cf_runs/cf-513/runner/box_av/logs; Q=$L/score_queue.txt
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
log() { echo "$(date -u +%FT%TZ) hold_l9_130_q: $*"; }
log "start: wait for the claim of the GRU 80k queue item"
until [ -d "$L/claims/scoreq_${A6}_80k_ts_c8192_ts_c1024" ]; do
  [ "$(date -u +%H)" -ge 3 ] && [ "$(date -u +%H)" -lt 12 ] && { log "03:00 UTC with no claim of the GRU item"; break; }
  sleep 60
done
sed -i 's/^#HOLD //' "$Q"
echo "$(date -u +%FT%TZ) QUEUE HOLD END: the [L9] 130k queue item (ts, ts_c8192) can go ($(cat "$L/claims/scoreq_${A6}_80k_ts_c8192_ts_c1024/box" 2> /dev/null || echo 'no GRU claim') took the GRU 80k item)" >> "$L/events.log"
log "end"
