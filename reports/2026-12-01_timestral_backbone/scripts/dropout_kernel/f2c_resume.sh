#!/bin/bash
# cf#513: a save of the code f2c21236 with --dropout 0.1 (its slow path: no fused attention, no compile) resumes on the
# new code (the fused attention with dropout, compiled layers). A tiny model at the head size of the run (heads of 32),
# 3 steps, a save at step 3, then 3 steps of the resume.
#   CUDA_VISIBLE_DEVICES=<gpu> bash f2c_resume.sh <dir of code f2c21236> <dir of the new code> <work dir>
set -euo pipefail
OLD=$1; NEW=$2; D=$3
FLAGS="--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule ramp --window 1024 --width 64 --heads 2
       --encoder-layers 2 --forecaster-layers 2 --batch-size 4 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375
       --mixup-p 0.3 --seed 1 --steps 6 --lr 1e-3 --warmup 2 --schedule linear --forecast-block 8 --late-queries off
       --latent-sphere true --dropout 0.1 --save-at 3 --save-every 1000 --log-every 1 --run-name d"
rm -rf "$D/old" "$D/new"
(cd "$OLD" && git log -1 --format='old code: %h' && python3 train.py $FLAGS --save-dir "$D/old")
(cd "$NEW" && git log -1 --format='new code: %h' && python3 train.py $FLAGS --save-dir "$D/new" --resume "$D/old/d_0k.pth")
