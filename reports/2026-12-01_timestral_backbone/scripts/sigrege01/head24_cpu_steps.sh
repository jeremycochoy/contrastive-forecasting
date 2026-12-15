#!/bin/bash
# 3 training steps of the run timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k (width 192, 8 heads of 24) on the
# CPU, with synthetic rows only, window 1,024 and batch 8 (cf#513, the kernels of all heads). --covariates needs real
# rows, thus the steps have no --covariates: each synthetic row is a series of its own.
#
#   head24_cpu_steps.sh <code dir> <out dir> <torch|fused>
#
# fused: the kernels of kernels.py in the interpreter of Triton (TRITON_INTERPRET=1). The steps use 4 threads, thus 2
# codes run the same sums on the CPU. head24_compare.py compares 2 out dirs.
set -euo pipefail
code=$1 out=$2 kernels=$3
mkdir -p "$out"
cd "$out"
interpret=0
[ "$kernels" = fused ] && interpret=1
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TRITON_INTERPRET=$interpret CUDA_VISIBLE_DEVICES= python3 "$code/train.py" \
    --arch timestral --query-tokens --rep-weight 0 --ema-schedule constant --window 1024 --batch-size 8 --width 192 \
    --heads 8 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 1 --steps 3 \
    --lr 1e-3 --warmup 1 --schedule linear --device cpu --compile false --kernels "$kernels" --log-every 1 \
    --save-every 1000 --run-name w192h8 --save-dir "$out/checkpoints" > "$out/train.log" 2>&1
echo "$out: exit 0"
