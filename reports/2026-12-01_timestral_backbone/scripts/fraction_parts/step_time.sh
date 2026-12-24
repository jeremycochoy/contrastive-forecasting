#!/bin/bash
# The step time of the run timestral_w4096_tau25_cw1_ema0 before and after round 8 of #513, on one GPU, in turns:
# old (the code before round 8), new (the default fraction and its 2 new CSV columns), new_no_pair (the run of round 8,
# --representation-pair false). 256 rows of 4,096 values, the same batch at each step.
#   step_time.sh <old code folder> <new code folder> <batch file> <out folder> [rounds]
set -euo pipefail
old=$1 new=$2 batch=$3 out=$4 rounds=${5:-2}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for round in $(seq 1 "$rounds"); do
    for arm in old new new_no_pair; do
        code=$new extra=""
        [ "$arm" = old ] && code=$old
        [ "$arm" = new_no_pair ] && extra="--representation-pair false"
        python3 "$here/step_time.py" --code "$code" --label "${arm}_r$round" --batch-file "$batch" --extra "$extra" \
            --csv-dir "$out/csv" --out "$out/step_time.jsonl" > "$out/${arm}_r$round.log" 2>&1
        tail -1 "$out/${arm}_r$round.log"
    done
done
