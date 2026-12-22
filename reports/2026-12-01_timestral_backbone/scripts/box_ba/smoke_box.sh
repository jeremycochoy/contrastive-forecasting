#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md, "Checks, heads, rules": "At READY, before the first trainer of a box: a GPU smoke test
# of each row of the queue (20 steps, batch 64): no crash, a finite loss"). On the box, for one row: train.py of CODE with the FLAGS
# of the run.env of the row (batch 64, the learning-rate schedule and the EMA schedule of the real run) and 2 more flags that change
# no value of a step: --log-every 1 (a CSV flush at each step) and --save-dir <smoke folder> (no file in the run folder). At 20 rows
# of the losses CSV, SIGTERM to the trainer (the real run continues there). A sampler of nvidia-smi gives the peak memory of the GPU.
# The last line: "smoke: rows <n> rc <code> peak <MiB> MiB" (rc: 143 after the SIGTERM at 20 rows, else the exit code of train.py).
#   (on the box) CUDA_VISIBLE_DEVICES=<GPU> bash smoke_box.sh <run.env> <smoke folder> > <log> 2>&1
set -uo pipefail
ENV=${1:?}; S=${2:?}; G=${CUDA_VISIBLE_DEVICES:?}
source "$ENV"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS OPENBLAS_NUM_THREADS=$TRAIN_THREADS
[ -n "${TRAIN_ALLOC_CONF:-}" ] && export PYTORCH_CUDA_ALLOC_CONF=$TRAIN_ALLOC_CONF
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # the local copy (--data-root): no Hub token for the smoke test
mkdir -p "$S/ckpt"; cd "$S" || exit 2
echo "$(date -u +%FT%TZ) smoke: GPU $G, python3 $CODE/train.py $FLAGS --log-every 1 --save-dir $S/ckpt"
( while sleep 1; do nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$S/gpu_mem.txt" 2> /dev/null &
smp=$!
python3 "$CODE/train.py" $FLAGS --log-every 1 --save-dir "$S/ckpt" > "$S/train.log" 2>&1 &
pid=$!
csv="$S/ckpt/${RUN}_losses.csv"; end=$(( $(date +%s) + 1200 )); rows=0
while kill -0 "$pid" 2> /dev/null; do
  rows=$(( $(wc -l < "$csv" 2> /dev/null || echo 1) - 1 )); [ "$rows" -lt 0 ] && rows=0
  [ "$rows" -ge 20 ] && { kill -TERM "$pid"; break; }
  [ "$(date +%s)" -lt "$end" ] || { echo "$(date -u +%FT%TZ) smoke: TIMEOUT: $rows rows after 20 min"; kill -TERM "$pid"; break; }
  sleep 2
done
wait "$pid"; rc=$?
kill "$smp" 2> /dev/null
rows=$(( $(wc -l < "$csv" 2> /dev/null || echo 1) - 1 )); [ "$rows" -lt 0 ] && rows=0
peak=$(sort -n "$S/gpu_mem.txt" 2> /dev/null | tail -n 1)
grep -m 1 ' parameters, ' "$S/train.log"; grep -m 1 '^first batch' "$S/train.log"
grep -E '^\[ *[0-9]+\] loss=' "$S/train.log" | sed -n '1p;10p;20p'
grep -m 3 -i -E 'error|traceback|nan|inf' "$S/train.log" | cut -c1-200
echo "smoke: rows $rows rc $rc peak ${peak:-?} MiB"
