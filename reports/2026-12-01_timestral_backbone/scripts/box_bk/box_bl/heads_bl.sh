#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC): the heads of [L9-Fixed] on cf-513bl, one at a time, for each stop of
# STOPS (run.env: 10 20 40; an argument gives other stops). First it waits for the end of the GPU tests of the code (gpu_tests: end in
# /workspace/logs/gpu_tests_756450d0.log, each pytest exit code 0). For each stop: it waits for checkpoints/<run>_<k>k.pth (relay_bl.sh
# puts it there from S3 through a .part file, with the ETag check) and for its load on the CPU, then the head of the head_job of
# follow_heads.sh: train_head.py of HEAD_CODE through head_lookahead.py, --backbone <save> --head resblock HEAD_FLAGS, from heads/, 3
# tries. head_sampler.sh samples the GPU and the head CSV. At the end: heads/<k>k.done ("save <path>", "head <path>"). Log lines:
# logs/heads_bl.log (HEAD START, HEAD END, HEAD FAILED, HEAD HOLD).
#   cd <run folder> && setsid -f nohup bash heads_bl.sh ["<stops>"] >> logs/heads_bl.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
[ $# -ge 1 ] && STOPS=$1
G=${CUDA_VISIBLE_DEVICES:-0}
log() { echo "$(date -u +%FT%TZ) heads (cf-513bl GPU $G): $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
HEAD=(python3 "${HEAD_CODE:-$CODE}/train_head.py")
if [ -n "${HEAD_LOOKAHEAD:-}" ]; then export HEAD_LOOKAHEAD; HEAD=(python3 "$R/head_lookahead.py" "${HEAD_CODE:-$CODE}/train_head.py"); fi
mkdir -p "$R/heads" "$R/logs" "$R/checkpoints"
T=/workspace/logs/gpu_tests_756450d0.log
log "start: $RUN, stops $STOPS, head code ${HEAD_CODE:-$CODE}, HEAD_FLAGS '${HEAD_FLAGS:-}', HEAD_LOOKAHEAD ${HEAD_LOOKAHEAD:-none}; wait for the GPU tests"
until grep -q "gpu_tests: end$" "$T" 2> /dev/null; do sleep 20; done
bad=$(grep -E "gpu_tests: end tests/.*: rc [1-9]" "$T" | wc -l)
[ "$bad" = 0 ] || { log "HEAD HOLD: $bad GPU test files failed ($T): no head"; exit 2; }
log "the GPU tests passed (each pytest exit code 0)"
for k in $STOPS; do
  [ -s "$R/heads/${k}k.done" ] && { log "${k}k: head done before"; continue; }
  save=$R/checkpoints/${RUN}_${k}k.pth
  until [ -s "$save" ] && OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python3 -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" "$save" 2> /dev/null; do sleep 30; done
  log "HEAD START ${k}k: save $save (it loads on the CPU)"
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
