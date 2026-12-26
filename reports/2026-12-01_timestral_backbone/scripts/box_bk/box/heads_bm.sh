#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 12:50 UTC: the 130k head on GPU 0 of cf-513bm after the trainer, with the token of
# run.env, then its 3 scores on GPU 1): the heads of the stops of the argument (default 130) on the GPU of CUDA_VISIBLE_DEVICES (0), one at a
# time, after the end of the trainer. For each stop: wait for the file stop and the end line of supervise.sh (stop_at.sh stops the trainer
# right after its 130k save), and for a free GPU; the whole save of the stop (the newest start: <run>[_r<n>]_<k>k.pth and its _optimizer.pth
# load on the CPU); the head of follow_heads.sh (train_head.py of HEAD_CODE through head_lookahead.py, --backbone <save> --head resblock
# HEAD_FLAGS, from heads/, 3 tries); head_sampler.sh samples the GPU and the head CSV (logs/head<k>_gpu.csv, logs/head<k>_rows.tsv); at the
# end heads/<k>k.done ("save <path>", "head <path>"): scores_gpu1_bk.sh on GPU 1 then scores it. Log lines: logs/heads_bm.log.
#   cd <run folder> && CUDA_VISIBLE_DEVICES=0 setsid -f nohup bash heads_bm.sh ["<stops>"] >> logs/heads_bm.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=${CUDA_VISIBLE_DEVICES:?give the GPU in CUDA_VISIBLE_DEVICES}
source "$R/run.env"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
STOPS=${1:-130}
log() { echo "$(date -u +%FT%TZ) heads (cf-513bm GPU $G): $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
save_of() {
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
whole() {
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$1" "${1%.pth}_optimizer.pth" 2>&1 | tail -n 1
}
HEAD=(python3 "${HEAD_CODE:-$CODE}/train_head.py")
if [ -n "${HEAD_LOOKAHEAD:-}" ]; then export HEAD_LOOKAHEAD; HEAD=(python3 "$R/head_lookahead.py" "${HEAD_CODE:-$CODE}/train_head.py"); fi
mkdir -p "$R/heads" "$R/logs"
log "start: $RUN, stops $STOPS, head code ${HEAD_CODE:-$CODE}, HEAD_FLAGS '${HEAD_FLAGS:-}', HEAD_LOOKAHEAD ${HEAD_LOOKAHEAD:-none}, token file $HF_TOKEN_FILE; wait for the end of the trainer"
until [ -e "$R/stop" ] && grep -q -E 'stop file, end|EMERGENCY save|starts used, end' "$R/logs/supervise.log" 2> /dev/null; do sleep 30; done
log "the trainer ended: $(tail -n 2 "$R/logs/supervise.log" | paste -sd'|')"
for k in $STOPS; do
  [ -s "$R/heads/${k}k.done" ] && { log "${k}k: head done before"; continue; }
  until save=$(save_of "$k"); [ -n "$save" ] && [ "$(whole "$save")" = "step $(( k * 1000 ))" ]; do sleep 30; done
  until [ "$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ] 2> /dev/null; do sleep 15; done
  log "HEAD START ${k}k: save $save (step $(( k * 1000 )), both files load)"
  name=$(basename "$save" .pth); head=""
  bash "$R/head_sampler.sh" "$R" "$k" "$R/heads/checkpoints/${name}_resblock_losses.csv" "$R/heads/checkpoints/${name}_resblock_final.pth" "$G" >> "$R/logs/head_sampler.log" 2>&1 &
  for t in 1 2 3; do
    log "${k}k: try $t: train_head.py --backbone $save --head resblock ${HEAD_FLAGS:-}"
    (cd "$R/heads" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
      "${HEAD[@]}" --backbone "$save" --head resblock ${HEAD_FLAGS:-} >> "$R/logs/head_${k}k.log" 2>&1)
    log "${k}k: try $t: exit code $?"
    head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
    [ -n "$head" ] && break
  done
  [ -n "$head" ] || { log "HEAD FAILED ${k}k after 3 tries"; continue; }
  printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/${k}k.tmp" && mv "$R/heads/${k}k.tmp" "$R/heads/${k}k.done"
  log "HEAD END ${k}k: $head"
done
log "end: stops $STOPS"
