#!/bin/bash
# cf#513, 2026-12-15: runs on cf-513v for p2_head_measure_v.sh. It starts one head (the command of follow_heads.sh of the
# phase-2 run folder, with --log-every 50 and no save before the stop) and nvidia-smi each second, in the folder M, and
# writes their PIDs to head.pid and smi.pid. The token goes from its root-only file to the environment of the head only.
#   bash p2_head_measure_box.sh <M> <run folder> <code folder> <backbone> <k>
set -uo pipefail
M=$1; RUNF=$2; CODE=$3; F=$4; K=$5
cd "$M" || exit 2
source "$RUNF/run.env"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
export HEAD_LOOKAHEAD OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS
cmd=(python3 "$RUNF/head_lookahead.py" "$CODE/train_head.py" --backbone "$F" --head resblock $HEAD_FLAGS --log-every 50
     --save-every 1000000 --run-name "p2_head_measure_${K}k" --save-dir "$M/checkpoints")
echo "$(date -u +%FT%TZ) HEAD_LOOKAHEAD $HEAD_LOOKAHEAD threads $HEAD_THREADS token $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no): ${cmd[*]}" > head.log
nohup setsid "${cmd[@]}" >> head.log 2>&1 < /dev/null &
echo $! > head.pid
nohup setsid nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 > gpu.csv 2>&1 < /dev/null &
echo $! > smi.pid
sleep 3
echo "head $(cat head.pid) $(ps -o args= -p "$(cat head.pid)" | cut -c1-60), nvidia-smi $(cat smi.pid)"
