#!/bin/bash
# cf#513, 2026-12-20: the S3 loop of the elisa run (s3_local_copy.py each SLEEP s, default 300). The file STOP_FILE ends it.
#   setsid -f nohup bash s3_loop.sh >> logs/s3_loop.log 2>&1 < /dev/null
set -uo pipefail
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
PY=/home/jupyter/rnd/.venv/bin/python3   # boto3
SLEEP="${SLEEP:-300}"; STOP_FILE="${STOP_FILE:-$W/STOP_S3_LOOP}"
echo "$(date -u +%FT%TZ) s3_loop: start, a pass each $SLEEP s, stop file $STOP_FILE"
while [ ! -e "$STOP_FILE" ]; do
  echo "$(date -u +%FT%TZ) s3_loop: pass"
  timeout 3600 nice -n 10 "$PY" "$W/s3_local_copy.py" "$D" "$D/s3_record.tsv" || echo "$(date -u +%FT%TZ) s3_loop: the pass failed (rc $?)"
  sleep "$SLEEP"
done
echo "$(date -u +%FT%TZ) s3_loop: end"
