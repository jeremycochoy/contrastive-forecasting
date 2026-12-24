#!/usr/bin/env bash
# The peak GPU memory and the speed of a training step at --window 4096 with the fused attention kernel (#513,
# implement brief round 6), and the peak of a head on a save of 4,096 values. One process at a time on one GPU.
#     fused_w4096.sh <old code folder> <new code folder> <out folder> <GPU> steps|head [batch sizes of the head]
# Each code folder is a `git archive` of its commit: the old code (223eba6a) has the math kernel. steps: the new code at
# 16, 32 and 64 rows for each loss, with only the fused kernels, then the speed in turns. head: the resblock head of each
# code on the align 2k save of the smoke run of 4,096 values (smoke_w4096.sh), 30 steps of the Hub stream at each batch
# size (64,128,192: a line to the 256 rows of a head).
# Each process also gives its peak in nvidia-smi, with the CUDA context (scripts/gpu_peak_probe.py, 0.5 s samples).
set -euo pipefail
old=$1 new=$2 out=$3 gpu=$4 part=$5
export CUDA_VISIBLE_DEVICES=$gpu
mem=reports/2026-12-01_timestral_backbone/scripts/window_memory.py
mkdir -p "$out"

peak() {   # peak <name> <command ...>: run the command, with the peak of its process
    local name=$1
    shift
    "$@" > "$out/$name.log" 2>&1 &
    local pid=$!
    python3 "$new/scripts/gpu_peak_probe.py" --root-pid "$pid" --gpu "$gpu" --interval 0.5 \
        --out "$out/${name}_peak.json" > /dev/null &
    wait "$pid"
    wait
}

if [ "$part" = steps ]; then
    for loss in align contrastive; do
        peak "fused_$loss" python3 "$new/$mem" --window 4096 --batch-sizes 16,32,64 --loss "$loss" --steps 20 \
            --kernel fused --out "$out/fused_$loss.json"
    done
    for round in 1 2; do   # 64 rows of 4,096 values and 256 rows of 1,024 values: the same values in a step
        peak "turns${round}_old_w4096" python3 "$old/$mem" --window 4096 --batch-sizes 64 --steps 10 \
            --out "$out/turns${round}_old_w4096.json"
        peak "turns${round}_new_w4096" python3 "$new/$mem" --window 4096 --batch-sizes 64 --steps 10 --kernel fused \
            --out "$out/turns${round}_new_w4096.json"
        peak "turns${round}_old_w1024" python3 "$old/$mem" --window 1024 --batch-sizes 256 --steps 10 \
            --out "$out/turns${round}_old_w1024.json"
    done
else
    HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
    export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
    save=/home/jupyter/cf_runs/cf-513/smoke_w4096/smoke_w4096_align_2k.pth
    for batch in ${6//,/ }; do
        for code in new old; do
            cd "${!code}"
            peak "head_${code}_b$batch" python3 train_head.py --backbone "$save" --steps 30 --batch-size "$batch" \
                --log-every 10 --save-every 1000000 --save-dir "$out/heads_${code}_b$batch"
        done
    done
fi
