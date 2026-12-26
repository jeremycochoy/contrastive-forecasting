#!/bin/bash
# cf#513, 2026-12-24 01:1x UTC: the seed 3 80k head on cf-513bj GPU 1 right after its [F+Lrep] 40k head (near 01:40 UTC). cf-513bg took the
# seed 3 40k head at 01:12 (its gap score took 5 min), so bj takes the 80k head (the order of the orchestrator: the 80k head as soon as
# its pair is in S3, no GPU waits). The [F+Lrep] head ends near 01:38 and the 80k pair is in S3 near 01:45: logs/HOLD_cf-513bj_gpu1
# (written at the start, while the [F+Lrep] head runs) holds the next job until the pair is in S3, or until 02:30 UTC.
#   setsid -f nohup bash hold_bj_c3_80k.sh >> logs/hold_bj_c3_80k.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs; HOLD=$L/HOLD_cf-513bj_gpu1
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
log() { echo "$(date -u +%FT%TZ) hold_bj_c3_80k: $*"; }
in_s3() { grep -q -E "/ckpt/${C3}(_r[0-9]+)?_80k_optimizer\.pth$" "$CF/$C3/s3_box_record.tsv" 2> /dev/null \
  && grep -q -E "/ckpt/${C3}(_r[0-9]+)?_80k\.pth$" "$CF/$C3/s3_box_record.tsv" 2> /dev/null; }
touch "$HOLD"; log "start: $HOLD written"
until in_s3; do
  [ "$(date -u +%H%M)" -ge 0230 ] && [ "$(date -u +%H)" -lt 12 ] && { log "02:30 UTC with no 80k pair in S3"; break; }
  sleep 30
done
rm -f "$HOLD"
echo "$(date -u +%FT%TZ) BJ HOLD END: $(in_s3 && echo 'the seed 3 80k pair is in S3' || echo 'no seed 3 80k pair at 02:30'), the hold of cf-513bj GPU 1 goes" >> "$L/events.log"
log "end"
