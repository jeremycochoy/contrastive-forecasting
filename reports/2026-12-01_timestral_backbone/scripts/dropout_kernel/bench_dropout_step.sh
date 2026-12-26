#!/bin/bash
# cf#513: the step time at --dropout 0 and 0.1 in turns (0, 0.1, 0, 0.1, 0, 0.1), one process for each arm, on one GPU.
#   CUDA_VISIBLE_DEVICES=<gpu> [FIRST=1 LAST=3] bash bench_dropout_step.sh <code dir> <batch> <out.jsonl>
set -euo pipefail
CODE=$1; BATCH=$2; OUT=$3; HERE=$(dirname "$0")
for round in $(seq "${FIRST:-1}" "${LAST:-3}"); do
  for p in 0 0.1; do
    python3 "$HERE/bench_dropout_step.py" --code "$CODE" --dropout "$p" --batch "$BATCH" --out "$OUT" --label "round $round"
  done
done
