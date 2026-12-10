#!/bin/bash
# The 300-step smokes of --covariates (#513, item 8 of the brief): the command of timestral_w4096_align with and
# without --covariates, at one batch size, one after the other on one GPU of elisa. Each smoke writes its log and the
# peak GPU memory of its process tree (scripts/gpu_peak_probe.py).
#   smoke_300.sh <gpu> <batch size> <out dir>
set -euo pipefail
GPU=$1 BATCH=$2 OUT=$3
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
mkdir -p "$OUT"
export HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for arm in covariates plain; do
  flags=""
  [ "$arm" = covariates ] && flags="--covariates"
  cd "$REPO"
  nice -n 19 /usr/bin/python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 \
    --run-name "smoke_$arm" $flags --batch-size "$BATCH" --log-every 50 --save-every 100000 --save-at "" \
    --save-dir "$OUT/ckpt_$arm" > "$OUT/$arm.log" 2>&1 &
  pid=$!
  /usr/bin/python3 scripts/gpu_peak_probe.py --root-pid "$pid" --gpu "$GPU" --interval 1 --out "$OUT/peak_$arm.json" &
  probe=$!
  until grep -q "^\[ *300\]" "$OUT/$arm.log" || ! kill -0 "$pid" 2>/dev/null; do sleep 5; done
  kill "$pid" 2>/dev/null || true
  wait "$probe" || true
done
