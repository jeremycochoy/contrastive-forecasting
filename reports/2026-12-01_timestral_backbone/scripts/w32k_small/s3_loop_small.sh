#!/bin/bash
# cf#513, 2026-12-21: s3_loop.sh of w32k_c_rep1c for a small run (TAG S64 or S128): s3_local_copy.py of w32k_c_rep1c on the
# run folder each SLEEP s (default 300): each whole save to s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/, with the
# optimizer files of the stops 10 20 40 60 80 and of the newest save, and the head finals. The file STOP_S3_<TAG> ends it.
#   setsid -f nohup bash s3_loop_small.sh <TAG> >> logs/s3_loop_<TAG>.log 2>&1 < /dev/null
set -uo pipefail
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
PY=/home/jupyter/rnd/.venv/bin/python3   # boto3
SLEEP="${SLEEP:-300}"; STOP_FILE="$W/STOP_S3_$TAG"
echo "$(date -u +%FT%TZ) s3_loop ($TAG): start, a pass each $SLEEP s, stop file $STOP_FILE"
while [ ! -e "$STOP_FILE" ]; do
  echo "$(date -u +%FT%TZ) s3_loop ($TAG): pass"
  timeout 3600 nice -n 10 "$PY" "$CF/w32k_c_rep1c/s3_local_copy.py" "$D" "$D/s3_record.tsv" || echo "$(date -u +%FT%TZ) s3_loop ($TAG): the pass failed (rc $?)"
  sleep "$SLEEP"
done
echo "$(date -u +%FT%TZ) s3_loop ($TAG): end"
