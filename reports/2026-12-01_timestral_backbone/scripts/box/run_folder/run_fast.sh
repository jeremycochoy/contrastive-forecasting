#!/bin/bash
# Round 5 of cf#513 (the switch to the fast code): a copy of run.sh that reads run_fast.env (CODE: the fast code).
# One start of the trainer of the run of this folder (cf#513). run_fast.env gives the command of the PR
# comment (FLAGS) and the code folder. The trainer writes its saves and its losses CSV to
# checkpoints/ of this folder (the default --save-dir). With an argument (the newest whole save,
# from supervise_fast.sh), the start adds --resume <save>: the trainer then writes <run>_r<n>_*.
# The trainer PID goes to trainer.pid (stop_at.sh reads it). The exit code is that of the trainer.
#   bash run_fast.sh [<save to resume>]
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run_fast.env"
cd "$R" || exit 2
export OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS OPENBLAS_NUM_THREADS=$TRAIN_THREADS
# Round 3 (the user, 2026-12-02): a read token of the Hub on each box, in the file HF_TOKEN_FILE of run_fast.env
# (root only; never in a log). With no file: the anonymous stream.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
resume=()
[ $# -ge 1 ] && resume=(--resume "$1")
echo "$(date -u +%FT%TZ) run.sh: python3 $CODE/train.py $FLAGS ${resume[*]+${resume[*]}} (threads $TRAIN_THREADS, Hub token: $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no))"
python3 "$CODE/train.py" $FLAGS ${resume[@]+"${resume[@]}"} &
pid=$!
echo "$pid" > "$R/trainer.pid"
wait "$pid"
