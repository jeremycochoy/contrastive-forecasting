#!/bin/bash
# cf#513, 2026-12-17: the S3 part of box_final_check.sh for the runs of cf-513am whose jobs ended, before the end of the
# patch-16 run (the box keeps its files): for each run and its stops, s3_heads_check.py (the head final and its optimizer
# file in S3 with the bytes of the box, the elisa copy of the head final with the same md5), eval_to_s3.py (the eval folders
# of each stop from elisa to S3), s3_complete_check.py (the save pairs of the box in S3).
#   bash s3_checks_done_runs.sh <run>:<k>,<k>,... [...] > logs/s3_checks_<time>.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; PY=/home/jupyter/rnd/.venv/bin/python3; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box
BOX=root@76.71.90.228; PORT=41463
log() { echo "$(date -u +%FT%TZ) s3_checks: $*"; }
for item in "$@"; do
  run=${item%%:*}; stops=$(tr ',' ' ' <<< "${item#*:}")
  log "== $run: stops $stops"
  timeout 900 "$PY" "$W/s3_heads_check.py" "$run" "$BOX" "$PORT" "$stops" 2>&1 | tail -n 1
  for k in $stops; do timeout 900 "$PY" "$W/eval_to_s3.py" "$run" "$k" 2>&1 | tail -n 1; done
  timeout 1800 "$PY" "$S/s3_complete_check.py" "$run" "$BOX" "$PORT" --stops "$stops" --keep-optimizer "$stops" 2>&1 | grep -E "NOT|COMPLETE" | cut -c1-200
done
log "end"
