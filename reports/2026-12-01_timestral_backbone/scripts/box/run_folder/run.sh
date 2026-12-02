#!/bin/bash
# One start of the trainer of the run of this folder (cf#513). run.env gives the command of the PR
# comment (FLAGS) and the code folder. The trainer writes its saves and its losses CSV to
# checkpoints/ of this folder (the default --save-dir). With an argument (the newest whole save,
# from supervise.sh), the start adds --resume <save>: the trainer then writes <run>_r<n>_*.
# The trainer PID goes to trainer.pid (stop_at.sh reads it). The exit code is that of the trainer.
#   bash run.sh [<save to resume>]
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
cd "$R" || exit 2
export OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS OPENBLAS_NUM_THREADS=$TRAIN_THREADS
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # the anonymous stream (brief of cf#513)
resume=()
[ $# -ge 1 ] && resume=(--resume "$1")
echo "$(date -u +%FT%TZ) run.sh: python3 $CODE/train.py $FLAGS ${resume[*]+${resume[*]}} (threads $TRAIN_THREADS)"
python3 "$CODE/train.py" $FLAGS ${resume[@]+"${resume[@]}"} &
pid=$!
echo "$pid" > "$R/trainer.pid"
wait "$pid"
