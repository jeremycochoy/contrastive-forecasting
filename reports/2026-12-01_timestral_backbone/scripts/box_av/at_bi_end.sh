#!/bin/bash
# cf#513, 2026-12-24 01:3x UTC (the order of the orchestrator of 01:2x UTC: bi runs only the queue scores that need more than 32 GB; there
# is none, the [F] 40k scores ran on an RTX 5090): the end of cf-513bi after its GRU 80k 32,768 score. Wait for the event JOBS END
# cf-513bi (its dispatcher ends after the score) and the STOP COMPLETE line of the GRU 80k ts score (the puller of bi), then close_bi.sh.
#   setsid -f nohup bash at_bi_end.sh >> logs/at_bi_end.log 2>&1 < /dev/null
set -uo pipefail
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
log() { echo "$(date -u +%FT%TZ) at_bi_end: $*"; }
log "start"
until grep -q -E '^[^ ]+ JOBS END cf-513bi:' "$L/events.log" && grep -q -E "^[^ ]+ STOP COMPLETE $A6 80k \(GM-MASE/GM-CRPS\): ts [0-9]" "$L/events.log"; do sleep 60; done
log "the GRU 80k ts score is on elisa and the bi dispatcher ended: close_bi.sh"
cd "$W" && bash close_bi.sh >> "$L/close_bi.log" 2>&1
log "end: $(tail -n 1 "$L/close_bi.log" | cut -c1-200)"
