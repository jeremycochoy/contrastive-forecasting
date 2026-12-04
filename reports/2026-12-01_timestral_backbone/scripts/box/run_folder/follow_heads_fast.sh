#!/bin/bash
# Round 5 of cf#513 (the switch to the fast code): a copy of follow_heads.sh that reads run_fast.env. The head of a
# stop of OLD_HEAD_STOPS uses OLD_CODE (the head of the switch stop ends with its own code), the others CODE. While
# the file heads/hold exists, no new head starts (the parity check of the switch needs the whole GPU).
# The head follower of the run of this folder (cf#513). At each stop of STOPS, in order: wait for the
# whole save of the stop, then train the head of #486 on it, from heads/ of this folder:
#   python3 train_head.py --backbone <save> --head resblock
#   (the defaults: 30,000 steps, batch 256, head seed 20260722; the head code is CODE of run_fast.env)
# At most MAX_HEADS heads train at one time on the box, so the head of a stop can overlap the next stop.
# Round 3: MAX_HEADS=1 (the boxes share the anonymous Hub limit of one IP). A new follower can start
# while the head of an earlier follower trains: it waits, then skips a stop whose <k>k.done exists.
# The limit counts the heads of all runs of the box (run 2 of cf#513 trains next to the last heads of
# run 1): a new head waits while MAX_HEADS train_head.py processes run on the box. A head
# has 3 tries. A head that ends writes heads/<k>k.done ("save <path>", "head <path>"): the score loops
# read it. The heads stay in heads/checkpoints/ (the puller copies the finals to elisa and S3).
#   cd <run folder> && setsid -f nohup bash follow_heads_fast.sh >> logs/follow_heads_fast.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run_fast.env"
log() { echo "$(date -u +%FT%TZ) heads: $*"; }
# Round 3 (the user, 2026-12-02): a read token of the Hub on each box, in the file HF_TOKEN_FILE of run_fast.env
# (root only; never in a log). With no file: the anonymous stream.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
save_of() {  # the whole save of stop $1 (the newest start), or nothing
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
box_heads() {  # the count of the head trainers on the box, of all runs
  pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true
}
head_job() {  # the head of the save $2 of stop $1
  local k=$1 save=$2 name t head=""
  name=$(basename "$save" .pth)
  for t in 1 2 3; do
    log "${k}k: try $t: train_head.py --backbone $save --head resblock"
    code=$CODE; for s in ${OLD_HEAD_STOPS:-}; do [ "$s" = "$k" ] && code=$OLD_CODE; done
    log "${k}k: head code $code"
    (cd "$R/heads" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
      python3 "$code/train_head.py" --backbone "$save" --head resblock >> "$R/logs/head_${k}k.log" 2>&1)
    log "${k}k: try $t: exit code $?"
    head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
    [ -n "$head" ] && break
  done
  [ -n "$head" ] || { log "${k}k: HEAD FAILED after 3 tries"; return 1; }
  printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/${k}k.tmp" && mv "$R/heads/${k}k.tmp" "$R/heads/${k}k.done"
  log "${k}k: head done: $head"
}
mkdir -p "$R/heads"
log "start: $RUN, stops $STOPS, at most $MAX_HEADS heads at one time on the box"
for k in $STOPS; do
  [ -s "$R/heads/${k}k.done" ] && { log "${k}k: done before"; continue; }
  until save=$(save_of "$k"); [ -n "$save" ]; do sleep 30; done
  sleep 20   # the trainer writes the optimizer file after the backbone
  log "${k}k: save $save"
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_HEADS" ]; do sleep 30; done
  if [ "$(box_heads)" -ge "$MAX_HEADS" ]; then
    log "${k}k: $MAX_HEADS heads train on the box: wait"
    while [ "$(box_heads)" -ge "$MAX_HEADS" ]; do sleep 30; done
    sleep 10   # a head of an earlier follower writes its <k>k.done right after its python3 process
  fi
  if pgrep -f -- "train_head[.]py --backbone $save " > /dev/null; then
    log "${k}k: a head of an earlier follower trains on this save: wait"
    while pgrep -f -- "train_head[.]py --backbone $save " > /dev/null; do sleep 30; done
    sleep 10
  fi
  [ -s "$R/heads/${k}k.done" ] && { log "${k}k: done meanwhile (a head of an earlier follower)"; continue; }
  if [ -e "$R/heads/hold" ]; then
    log "${k}k: heads/hold exists: wait"
    while [ -e "$R/heads/hold" ]; do sleep 5; done
  fi
  head_job "$k" "$save" &
  sleep 60   # the python3 process of the head starts before the next count
done
wait
log "end: all stops"
