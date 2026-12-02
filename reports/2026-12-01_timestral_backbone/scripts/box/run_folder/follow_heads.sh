#!/bin/bash
# The head follower of the run of this folder (cf#513). At each stop of STOPS, in order: wait for the
# whole save of the stop, then train the head of #486 on it, from heads/ of this folder:
#   python3 train_head.py --backbone <save> --head resblock
#   (the defaults: 30,000 steps, batch 256, head seed 20260722; the head code is CODE of run.env)
# At most MAX_HEADS heads train at one time, so the head of a stop can overlap the next stop. A head
# has 3 tries. A head that ends writes heads/<k>k.done ("save <path>", "head <path>"): score_loop.sh
# reads it. The heads stay in heads/checkpoints/ (the puller copies the finals to elisa and S3).
#   cd <run folder> && setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
log() { echo "$(date -u +%FT%TZ) heads: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
save_of() {  # the whole save of stop $1 (the newest start), or nothing
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
head_job() {  # the head of the save $2 of stop $1
  local k=$1 save=$2 name t head=""
  name=$(basename "$save" .pth)
  for t in 1 2 3; do
    log "${k}k: try $t: train_head.py --backbone $save --head resblock"
    (cd "$R/heads" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
      python3 "$CODE/train_head.py" --backbone "$save" --head resblock >> "$R/logs/head_${k}k.log" 2>&1)
    log "${k}k: try $t: exit code $?"
    head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
    [ -n "$head" ] && break
  done
  [ -n "$head" ] || { log "${k}k: HEAD FAILED after 3 tries"; return 1; }
  printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/${k}k.tmp" && mv "$R/heads/${k}k.tmp" "$R/heads/${k}k.done"
  log "${k}k: head done: $head"
}
mkdir -p "$R/heads"
log "start: $RUN, stops $STOPS, at most $MAX_HEADS heads at one time"
for k in $STOPS; do
  [ -s "$R/heads/${k}k.done" ] && { log "${k}k: done before"; continue; }
  until save=$(save_of "$k"); [ -n "$save" ]; do sleep 30; done
  sleep 20   # the trainer writes the optimizer file after the backbone
  log "${k}k: save $save"
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_HEADS" ]; do sleep 30; done
  head_job "$k" "$save" &
done
wait
log "end: all stops"
