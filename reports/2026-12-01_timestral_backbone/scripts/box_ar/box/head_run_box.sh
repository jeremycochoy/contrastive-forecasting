#!/bin/bash
# cf#513, 2026-12-22 (cf-513ar): one head of a run folder on the box, as follow_heads.sh runs it (train_head.py of HEAD_CODE with
# HEAD_FLAGS of run.env, the Hub token of HF_TOKEN_FILE, HEAD_THREADS), with --resume <head save> when given. At the end it writes
# heads/<k>k.done ("save <path>", "head <path>"), as follow_heads.sh, so jobs_ar_v11.sh of elisa sees the end of the head. Its
# lines go to logs/follow_heads.log (a failure: "<k>k: HEAD FAILED"). The use: the 4 heads that stopped at about 01:08 UTC on
# 2026-12-22 (no step and no read for many minutes, one thread at 100 % CPU): the 2 heads of 80k resume from their 10k head save,
# the 2 heads of 10k start again from step 0.
#   cd <run folder> && setsid -f nohup bash head_run_box.sh <run folder> <k> <GPU> [<head save to resume>] >> logs/follow_heads.log 2>&1 < /dev/null
set -uo pipefail
R=${1:?}; K=${2:?}; G=${3:?}; RES=${4:-}
source "$R/run.env"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
log() { echo "$(date -u +%FT%TZ) heads: $*"; }
opt=$(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$K"k_optimizer.pth "$R/checkpoints/${RUN}_${K}k_optimizer.pth" 2> /dev/null | head -n 1)
[ -n "$opt" ] || { log "${K}k: HEAD FAILED (restart): no whole save of ${K}k"; exit 1; }
save=${opt%_optimizer.pth}.pth; name=$(basename "$save" .pth)
res=(); [ -n "$RES" ] && res=(--resume "$RES")
log "${K}k: restart on GPU $G (the stop of about 01:08 UTC): train_head.py --backbone $save --head resblock ${HEAD_FLAGS:-} ${res[*]:-}"
(cd "$R/heads" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
  python3 "${HEAD_CODE:-$CODE}/train_head.py" --backbone "$save" --head resblock ${HEAD_FLAGS:-} ${res[@]+"${res[@]}"} >> "$R/logs/head_${K}k.log" 2>&1)
rc=$?
head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
[ -n "$head" ] || { log "${K}k: HEAD FAILED (restart, exit code $rc)"; exit 1; }
printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/${K}k.tmp" && mv "$R/heads/${K}k.tmp" "$R/heads/${K}k.done"
log "${K}k: head done: $head (restart, exit code $rc)"
