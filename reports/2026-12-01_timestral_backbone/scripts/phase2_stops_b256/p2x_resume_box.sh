#!/bin/bash
# cf#513, 2026-12-16: runs on cf-513aj. The end of the phase-2 10k head (the order of the user of about 11:40 UTC: "We can
# finish it out of curiousity"): train_head.py of code_3c5e53e4 with the flags of follow_heads.sh (run.env of the phase-2
# folder: --covariates --data-root /workspace/gift --schedule linear --steps 15000, resblock, the default seed) and
# --resume <the 10k head save>, on the GPU of CUDA_VISIBLE_DEVICES. At the end it writes heads/10k.done (save, head), so
# the score loop of the folder makes the 3 scores. Phase 2 has the EMA momentum fixed at 0.99995.
#   cd <phase-2 folder> && CUDA_VISIBLE_DEVICES=<GPU> setsid -f nohup bash p2x_resume_box.sh >> logs/p2x_resume.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
log() { echo "$(date -u +%FT%TZ) p2x: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
save=$R/checkpoints/${RUN}_10k.pth; name=$(basename "$save" .pth); resume=$R/heads/checkpoints/${name}_resblock_10k.pth
[ -s "$save" ] && [ -s "$resume" ] && [ -s "${resume%.pth}_optimizer.pth" ] || { log "ABORT: no save or no head save"; exit 2; }
log "start on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}: train_head.py --backbone $save --head resblock $HEAD_FLAGS --resume $resume"
(cd "$R/heads" && OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
  python3 "$HEAD_CODE/train_head.py" --backbone "$save" --head resblock $HEAD_FLAGS --resume "$resume" >> "$R/logs/head_10k_resume.log" 2>&1)
log "train_head.py exit code $?"
head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
[ -n "$head" ] || { log "HEAD FAILED: no head final"; exit 2; }
printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/10k.tmp" && mv "$R/heads/10k.tmp" "$R/heads/10k.done"
log "head done: $head"
