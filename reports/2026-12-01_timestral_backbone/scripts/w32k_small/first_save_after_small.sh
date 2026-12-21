#!/bin/bash
# cf#513, 2026-12-21: first_save_after.sh of w32k_c_rep1c for a small run (TAG S64 or S128). It waits for the 1k save (the
# backbone and its optimizer file, both whole), then runs first_save_check.py of w32k_c_rep1c on the CPU (each AdamW state
# finite, forecast_query moves from 0) into logs/first_save_check_<TAG>.txt.
#   setsid -f nohup bash first_save_after_small.sh <TAG> >> logs/first_save_after_<TAG>.log 2>&1 < /dev/null
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
B=$D/checkpoints/${RUN}_1k.pth; O=$D/checkpoints/${RUN}_1k_optimizer.pth
source "$D/run.env"
echo "$(date -u +%FT%TZ) first_save_after ($TAG): wait for $(basename "$B") and its optimizer file"
until [ -s "$O" ] && [ $(( $(date +%s) - $(stat -c %Y "$O") )) -ge 30 ]; do sleep 30; done
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 python3 "$CF/w32k_c_rep1c/first_save_check.py" "$CODE" "$B" "$O" -- $FLAGS > "$W/logs/first_save_check_$TAG.txt" 2>&1
echo "$(date -u +%FT%TZ) first_save_after ($TAG): exit code $?: $(tail -n 1 "$W/logs/first_save_check_$TAG.txt")"
