#!/usr/bin/env bash
# The speed of the training step of round 4 (#513) against the code of the stopped runs, on one GPU of elisa: each
# loss with each code, one run at a time, 300 steps with the Hub stream, then a stop. The rate of steps 201 to 300
# is in the last log line.
#     speed_ab.sh <old code folder> <new code folder> <out folder> <GPU>
set -euo pipefail
old=$1 new=$2 out=$3 gpu=$4
export HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu
mkdir -p "$out"
for loss in align contrastive; do
    for code in old new; do
        label=${code}_${loss} folder=${!code}
        ( cd "$folder" && exec python3 train.py --arch timestral --query-tokens --loss "$loss" --steps 166000 \
            --save-every 1000000 --save-at "" --log-every 100 --save-dir "$out/$label" --run-name "$label" \
            > "$out/$label.log" 2>&1 ) &
        pid=$!
        until grep -q "\[    300\]" "$out/$label.log" || ! kill -0 "$pid" 2>/dev/null; do sleep 5; done
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        echo "$label $(grep -o '[0-9.]* steps/s' "$out/$label.log" | tail -n 1)"
    done
done
