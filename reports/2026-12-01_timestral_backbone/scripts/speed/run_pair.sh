#!/usr/bin/env bash
# A short run of the old and of the new code from the same save of a running run (#513, implement brief round 7): each
# code resumes the save with the flags of the run, at --batch-size <rows>, and stops after <steps> steps. One run at a
# time on one GPU. compare_pair.py compares the 2 losses CSVs: the resume (the step, the Hub row position, the mixup
# draws) and the loss curves.
#     run_pair.sh <old code folder> <new code folder> <save .pth> <loss> <rows> <steps> <out folder> <GPU>
set -euo pipefail
old=$1 new=$2 save=$3 loss=$4 rows=$5 steps=$6 out=$7 gpu=$8
HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$out"
start=$(python3 -c "import torch; print(torch.load('${save%.pth}_optimizer.pth', map_location='cpu', weights_only=False)['step'])")
for code in old new; do
    folder=${!code}
    rm -rf "$out/$code"
    ( cd "$folder" && exec nice -n 19 python3 train.py --arch timestral --query-tokens --window 4096 --loss "$loss" \
        --batch-size "$rows" --steps 166000 --resume "$save" --save-every 1000000 --save-at "" --log-every 50 \
        --save-dir "$out/$code" --run-name pair > "$out/$code.log" 2>&1 ) &
    pid=$!
    csv=$out/$code/pair_losses.csv
    until [ "$(cat "$csv" 2>/dev/null | wc -l)" -gt "$steps" ] || ! kill -0 "$pid" 2>/dev/null; do sleep 5; done
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    echo "$code: $(($(wc -l < "$csv") - 1)) steps from step $start, $(grep -o '[0-9.]* steps/s' "$out/$code.log" | tail -n 1)"
done
