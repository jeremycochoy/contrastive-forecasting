#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the stops of [L9-Fixed] on one GPU of cf-513bk (GPU 1), one job at a time. For each
# stop of STOPS (run.env: 10 20 40; an argument gives other stops, for example "80"), in order:
#   1. wait for the whole save of the stop (the newest start: <run>[_r<n>]_<k>k.pth and its _optimizer.pth both load on the CPU);
#   2. the head: train_head.py of HEAD_CODE through head_lookahead.py (HEAD_LOOKAHEAD), --backbone <save> --head resblock HEAD_FLAGS, from
#      heads/ (3 tries; the head_job of follow_heads.sh); head_sampler.sh samples the GPU and the head CSV (logs/head<k>_gpu.csv,
#      logs/head<k>_rows.tsv); at the end heads/<k>k.done ("save <path>", "head <path>");
#   3. the 3 scores of score_one.sh, one after the other: ts (the context 32,768 = the window), ts_c8192, ts_c1024 (logs/score_loop.log).
# A stop with heads/<k>k.done skips step 2; a score with eval/<k>k/<label>_<sha8>/end = ok is skipped. nvidia-smi samples the GPU of
# each score (logs/score<k>_<label>_gpu.csv): the SCORE END line gives its peak memory. The log lines: logs/stops_gpu1.log.
#   cd <run folder> && CUDA_VISIBLE_DEVICES=1 setsid -f nohup bash stops_gpu1_bk.sh ["<stops>"] >> logs/stops_gpu1.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=${CUDA_VISIBLE_DEVICES:?give the GPU in CUDA_VISIBLE_DEVICES}
source "$R/run.env"
source "$R/score.env"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
[ $# -ge 1 ] && STOPS=$1
LABELS="ts ts_c8192 ts_c1024"
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
log() { echo "$(date -u +%FT%TZ) stops (GPU $G): $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
save_of() {  # the save of stop $1 (the newest start), or nothing
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
whole() {  # the backbone $1 and its optimizer file both load on the CPU
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$1" "${1%.pth}_optimizer.pth" 2>&1 | tail -n 1
}
HEAD=(python3 "${HEAD_CODE:-$CODE}/train_head.py")
if [ -n "${HEAD_LOOKAHEAD:-}" ]; then export HEAD_LOOKAHEAD; HEAD=(python3 "$R/head_lookahead.py" "${HEAD_CODE:-$CODE}/train_head.py"); fi
mkdir -p "$R/heads" "$R/logs"
log "start: $RUN, stops $STOPS, head code ${HEAD_CODE:-$CODE}, HEAD_FLAGS '${HEAD_FLAGS:-}', HEAD_LOOKAHEAD ${HEAD_LOOKAHEAD:-none}, score code $SCORE_CODE, labels $LABELS"
for k in $STOPS; do
  if [ -s "$R/heads/${k}k.done" ]; then
    log "${k}k: head done before ($(sed -n 's/^head //p' "$R/heads/${k}k.done"))"
  else
    until save=$(save_of "$k"); [ -n "$save" ] && [ "$(whole "$save")" = "step $(( k * 1000 ))" ]; do sleep 30; done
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
  fi
  for label in $LABELS; do
    [ "$(cat "$R/eval/${k}k/${label}_$SHA/end" 2> /dev/null)" = ok ] && { log "${k}k $label: scored before"; continue; }
    log "SCORE START ${k}k $label"
    nohup setsid nvidia-smi -i "$G" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
      > "$R/logs/score${k}_${label}_gpu.csv" 2>&1 < /dev/null &
    smi=$!
    bash "$R/score_one.sh" "$k" "$label" >> "$R/logs/score_loop.log" 2>&1
    kill "$smi" 2> /dev/null
    peak=$(awk -F', ' '$3 ~ /^[0-9]+$/ {if ($3 + 0 > m) m = $3 + 0} END {print m + 0}' "$R/logs/score${k}_${label}_gpu.csv")
    log "SCORE END ${k}k $label: $(cat "$R/eval/${k}k/${label}_$SHA/end" 2> /dev/null) (peak GPU memory $peak MiB)"
  done
  log "STOP COMPLETE ${k}k"
done
log "end: stops $STOPS"
