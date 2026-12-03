#!/usr/bin/env bash
# The end-to-end check of a backbone of 4,096 values (#513, round 5), with the code of the smoke runs (smoke_w4096.sh):
# the resblock head, 200 steps on the 2k save of the align smoke run, on rows of 4,096 values of the Hub stream. Then
# B4 on 3 configurations, with the context of the window of the backbone (4,096 values) and with --context 1024.
#     e2e_w4096.sh <run folder> <GPU>
set -euo pipefail
dir=$1 gpu=$2
export HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu GIFT_EVAL=/home/jupyter/workspaces/gift-eval-data
cd "$dir/code"
save=../smoke_w4096_align_2k.pth head=../heads/smoke_w4096_align_2k_resblock_final.pth
configs='^(m4_hourly/short|bizitobs_application/long|bizitobs_service/long)$'
python3 train_head.py --backbone $save --steps 200 --log-every 50 --save-every 1000000 --save-dir ../heads
python3 score.py --backbone $save --head $head --configs "$configs" --out ../eval_w4096
python3 score.py --backbone $save --head $head --configs "$configs" --out ../eval_c1024 --context 1024
