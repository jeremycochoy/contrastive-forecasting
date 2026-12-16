#!/bin/bash
# The step time and the peak GPU memory of the run timestral_w4096_tau25_cw20 before and after round 10 of #513, on
# one GPU, in turns: old (the code before round 10), paper (the new code, the default fraction), matched (the new code,
# --forecast-negatives matched). 256 rows of 4,096 values, the same batch at each step. smi.txt gives the largest GPU
# memory of the process of each arm in nvidia-smi (with the CUDA context), sampled each second.
#   step_time.sh <old code folder> <new code folder> <batch file> <out folder> [rounds] [first round]
set -euo pipefail
old=$1 new=$2 batch=$3 out=$4 rounds=${5:-2} first=${6:-1}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for round in $(seq "$first" $((first + rounds - 1))); do
    for arm in old paper matched; do
        code=$new extra=""
        [ "$arm" = old ] && code=$old
        [ "$arm" = matched ] && extra="--forecast-negatives matched"
        python3 "$here/step_time.py" --code "$code" --label "${arm}_r$round" --batch-file "$batch" --extra "$extra" \
            --csv-dir "$out/csv" --out "$out/step_time.jsonl" > "$out/${arm}_r$round.log" 2>&1 &
        pid=$! peak=0
        while kill -0 "$pid" 2> /dev/null; do
            mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
                  awk -F', ' -v p="$pid" '$1 == p { print $2 }')
            [ -n "$mib" ] && [ "$mib" -gt "$peak" ] && peak=$mib
            sleep 1
        done
        wait "$pid"
        echo "${arm}_r$round: largest nvidia-smi memory of the process $peak MiB" | tee -a "$out/smi.txt"
        tail -1 "$out/${arm}_r$round.log"
    done
done
