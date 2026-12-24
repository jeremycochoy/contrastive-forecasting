#!/usr/bin/env bash
# The smoke runs of the query tokens of round 4 (#513): blocks of 1 to 8 patches, one pooled loss term.
# One run for each loss, 2,000 steps, at the same time on one GPU of elisa. The flags of the real runs
# (--steps 166000: the EMA ramp and the warmup of the stopped runs), a save at step 2,000, then a stop.
#     smoke_dhf8.sh <code commit> <run folder> <GPU>
set -euo pipefail
commit=$1 dir=$2 gpu=$3
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
mkdir -p "$dir/code"
git -C "$repo" archive "$commit" -- data.py loss.py model.py score.py timestral_blocks.py train.py train_head.py \
    gift_pretrain_index.json.gz paper/data/gift_eval/seasonal_naive.csv | tar -x -C "$dir/code"
( cd "$dir/code" && md5sum ./*.py gift_pretrain_index.json.gz > ../code_md5.txt && echo "$commit" > ../code_commit.txt )
export HF_TOKEN=$(cat /home/jupyter/contrastive-forecasting/experiments/hf_token.txt)
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" CUDA_VISIBLE_DEVICES=$gpu
declare -A extra=([smoke_dhf8_align]="" [smoke_dhf8_tau03]="--loss contrastive")
for run in smoke_dhf8_align smoke_dhf8_tau03; do
    ( cd "$dir/code" && exec nohup python3 train.py --arch timestral --query-tokens ${extra[$run]} --steps 166000 \
        --save-every 1000000 --save-at 2000 --log-every 100 --save-dir "$dir" --run-name "$run" \
        > "$dir/$run.log" 2>&1 ) &
    echo $! > "$dir/$run.pid"   # exec: the PID of the subshell is the PID of the training
done
# Stop each run after its save at step 2,000.
for run in smoke_dhf8_align smoke_dhf8_tau03; do
    ( while [ ! -s "$dir/${run}_2k_optimizer.pth" ]; do
          kill -0 "$(cat "$dir/$run.pid")" 2>/dev/null || exit 0
          sleep 20
      done
      sleep 5; kill "$(cat "$dir/$run.pid")"; echo "stopped after the 2k save: $(date -u '+%F %H:%M:%S UTC')" >> "$dir/$run.log"
    ) > /dev/null 2>&1 &
done
cat "$dir"/*.pid
