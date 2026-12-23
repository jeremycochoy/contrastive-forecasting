#!/bin/bash
# cf#513, 2026-12-23: the seed 3 80k head right after the [L9] 130k head on cf-513bg (the order of the orchestrator of about 18:0x UTC:
# "the seed 3 80k head runs on cf-513bg right after the [L9] 130k head, then the seed 3 10k, 20k and 40k heads"). The dispatcher of
# bg skips a head of PRIORITY whose pair is not in S3, so at the end of the [L9] 130k head it would start the seed 3 10k head.
# After the event HEAD START [L9] 130k on cf-513bg: when the seed 3 80k pair is not in S3, logs/HOLD_cf-513bg_gpu0 (no new job on bg).
# When the pair is in S3 (the S3 record of the run), the hold goes. At 04:00 UTC with no pair, the hold also goes (an event).
#   setsid -f nohup bash hold_bg_c3_80k.sh >> logs/hold_bg_c3_80k.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs; HOLD=$L/HOLD_cf-513bg_gpu0
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
log() { echo "$(date -u +%FT%TZ) hold_bg_c3_80k: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
in_s3() { grep -q -E "/ckpt/${C3}(_r[0-9]+)?_80k_optimizer\.pth$" "$CF/$C3/s3_box_record.tsv" 2> /dev/null \
  && grep -q -E "/ckpt/${C3}(_r[0-9]+)?_80k\.pth$" "$CF/$C3/s3_box_record.tsv" 2> /dev/null; }
n0=$(wc -l < "$L/events.log")
log "start: wait for HEAD START [L9] 130k on cf-513bg (events after line $n0)"
until tail -n +$((n0 + 1)) "$L/events.log" | grep -q -E '^[^ ]+ HEAD START \[L9\] 130k on cf-513bg '; do
  in_s3 && { log "the seed 3 80k pair is in S3 before the [L9] 130k head start: no hold"; exit 0; }
  sleep 30
done
in_s3 && { log "the seed 3 80k pair is in S3: no hold"; exit 0; }
touch "$HOLD"; ev "BG HOLD: the [L9] 130k head runs on cf-513bg. logs/HOLD_cf-513bg_gpu0 holds the next job until the seed 3 80k pair is in S3"
until in_s3; do
  [ "$(date -u +%H%M)" -ge 0400 ] && [ "$(date -u +%H)" -lt 12 ] && { rm -f "$HOLD"; ev "BG HOLD END: no seed 3 80k pair in S3 at 04:00 UTC, the hold goes (the seed 3 10k, 20k and 40k heads can start)"; exit 0; }
  sleep 60
done
rm -f "$HOLD"; ev "BG HOLD END: the seed 3 80k pair is in S3, the hold goes (the seed 3 80k head is next on cf-513bg)"
log "end"
