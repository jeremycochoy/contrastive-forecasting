#!/bin/bash
# Train heads of the search of #486 in one process, then score each one. The
# heads of one process can have different seeds, and they read one stream.
# The settings are those of train_trial.sh and score_trial.sh: GPU, CODE, BASE.
#
# Usage: GPU=1 BASE=<folder> bash run_search.sh <variation>:<seed>[,<seed>] ...
#   for example  b4_w1280_layer:20260723,20260724 b8_w640_layer:20260722
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/trial_env.sh"
BATCH="${BATCH:-256}"
TRAINER="$CODE/reports/2026-10-10_frequency_family_head/scripts/train_heads_tf32.py"
NO_TOKEN=(-u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1)
[ "$#" -gt 0 ] || { echo "usage: run_search.sh <variation>:<seed>[,<seed>] ..." >&2; exit 2; }
check_backbone || exit 2
mkdir -p "$HEADS" "$RES" "$LOGS" || exit 2

jobs="$LOGS/train.jsonl"; tags=()
: >"$jobs"
for spec in "$@"; do
  variation="${spec%%:*}"; seeds="${spec##*:}"
  python3 "$HERE/make_jobs.py" --heads "$HEADS" --out "$jobs.one" --backbone "$NAME=$BB" \
    --variations "$variation" --seeds "$seeds" --batch-size "$BATCH" --device "$DEVICE" --shape "$SHAPE" >/dev/null || exit 1
  cat "$jobs.one" >>"$jobs"
  for seed in ${seeds//,/ }; do tags+=("${NAME}_h${HK}_${variation}_s${seed}"); done
done
rm -f "$jobs.one"
if [ -s "$jobs" ]; then
  log "train: $(grep -c . "$jobs") heads, $DEVICE $GPU, code $CODE"
  env "${NO_TOKEN[@]}" PYTHONPATH="$CODE" CUDA_VISIBLE_DEVICES="$GPU" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
    python3 -u "$TRAINER" --jobs "$jobs" >>"$LOGS/train.log" 2>&1 </dev/null || { log "train FAILED"; exit 1; }
fi
log "TRAIN_END"
SCORE_JOBS="${SCORE_JOBS:-2}" bash "$HERE/score_trial.sh" "${tags[@]}"
