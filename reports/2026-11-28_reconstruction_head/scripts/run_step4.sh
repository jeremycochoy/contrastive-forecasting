#!/bin/bash
# Step 4 of #486: score one run of the paper with the new head, at its 8 stops.
# Each stop is one checkpoint of the run. The script downloads the checkpoints,
# trains one head for each stop in one process (one data stream), scores each
# head on the 97 configs, and deletes the checkpoints. It skips a stop that has
# its score, so a second start goes on where the first one stopped.
#
# Usage: GPU=0 VARIATION=<name of make_jobs.py> bash run_step4.sh <run> [<stop k> ...]
# Settings: GPU, CODE, VARIATION, SEED=20260722, STEP4=/home/jupyter/cf_runs/cf-486/step4
#           SCORE_JOBS=2, SKIP_TRAIN=1 (the heads exist), STEPS. For a dry run: STEPS=20
#           EVAL_EXPECT_CONFIGS=2 EVAL_CONFIG_FILTER='^(hospital|us_births/M)/short$'
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/trial_env.sh"
RUN="${1:?usage: run_step4.sh <run> [<stop k> ...]}"; shift
STOPS=("$@"); [ "${#STOPS[@]}" -gt 0 ] || STOPS=(10 25 50 75 100 125 150 166)
VARIATION="${VARIATION:?the variation of the head}"; SEED="${SEED:-20260722}"
STEP4="${STEP4:-/home/jupyter/cf_runs/cf-486/step4}"; MANIFEST="$STEP4/checkpoints.tsv"
BASE="$STEP4/$RUN"; HEADS="$BASE/heads"; RES="$BASE/results"; LOGS="$BASE/logs"
# Two processes can score different stops of one run: each one has its own folder of checkpoints and its own logs.
PART="$(IFS=_; echo "${STOPS[*]}")"; CKPT="$BASE/ckpt_$PART"
SCORE_JOBS="${SCORE_JOBS:-2}"; BATCH="${BATCH:-256}"
NO_TOKEN=(-u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1)
TRAINER="$CODE/reports/2026-10-10_frequency_family_head/scripts/train_heads_tf32.py"
EVAL_LOCAL="$CODE/reports/2026-08-08_rollout_depth/scripts/eval_local.sh"
mkdir -p "$HEADS" "$RES" "$LOGS" "$CKPT" || exit 2

tag(){ echo "${RUN}_bb${1}k_h${HK}_${VARIATION}_s${SEED}"; }
row(){ awk -F'\t' -v r="$RUN" -v k="$1" '$1==r && $2==k {print $3"\t"$5}' "$MANIFEST"; }
checkpoint(){ echo "$CKPT/${RUN}_${1}k.pth"; }

fetch(){  # <stop>: the checkpoint of a stop, with its SHA-256 when the manifest has one
  local k="$1" s3 sha file; file="$(checkpoint "$k")"
  [ -s "$file" ] && return 0
  IFS=$'\t' read -r s3 sha <<<"$(row "$k")"
  [ -n "$s3" ] || { log "no checkpoint of $RUN at ${k}k in $MANIFEST"; return 1; }
  aws s3 cp "$s3" "$file.part" --profile claude-code-ec2 --region us-west-2 --no-progress >>"$LOGS/fetch.log" 2>&1 || return 1
  if [ -n "$sha" ] && [ "$(sha256sum "$file.part" | cut -d' ' -f1)" != "$sha" ]; then
    log "the SHA-256 of $s3 is not that of the manifest"; rm -f "$file.part"; return 1; fi
  mv "$file.part" "$file"
}

score_one(){  # <stop>: the 97-config score of the head of a stop
  local k="$1" t dir; t="$(tag "$k")"; dir="$HEADS/$t"
  mkdir -p "$dir/gift" && echo "device=cuda configs=${EVAL_EXPECT_CONFIGS:-97} filter=${EVAL_CONFIG_FILTER:-} fbs=64" >"$dir/gift/protocol.txt" || return 1
  EVAL_DEVICE=cuda EVAL_FORECAST_BATCH_SIZE=64 EVAL_SHARDS=1 EVAL_STRATEGY=B4 WT="$CODE" BB_GPU="$GPU" CF_BB_SHAPE="$SHAPE" \
    CF393_EVAL_SLOTS="$SCORE_JOBS" CF393_EVAL_SLOTDIR="$BASE/evalslots" \
    bash "$EVAL_LOCAL" "$t" "$k" student "$(checkpoint "$k")" "$dir/qhead_${t}_final.pth" "$dir" "$RES/score_$t.txt" >>"$LOGS/score_$t.log" 2>&1 </dev/null
}

jobs="$LOGS/train_$PART.jsonl"; : >"$jobs"; todo=()
for k in "${STOPS[@]}"; do
  if [ -s "$RES/score_$(tag "$k").txt" ]; then log "$RUN ${k}k has its score"; continue; fi
  fetch "$k" || exit 1
  todo+=("$k")
  python3 "$HERE/make_jobs.py" --heads "$HEADS" --out "$jobs.one" --backbone "${RUN}_bb${k}k=$(checkpoint "$k")" \
    --variations "$VARIATION" --seeds "$SEED" --steps "$STEPS" --save-every 1000000 --batch-size "$BATCH" --device "$DEVICE" --shape "$SHAPE" >/dev/null || exit 1
  cat "$jobs.one" >>"$jobs"
done
rm -f "$jobs.one"
[ "${#todo[@]}" -gt 0 ] || { log "$RUN: nothing to do"; exit 0; }
if [ -s "$jobs" ] && [ -z "${SKIP_TRAIN:-}" ]; then
  log "$RUN: train $(grep -c . "$jobs") heads, $DEVICE $GPU, $VARIATION, code $CODE"
  env "${NO_TOKEN[@]}" PYTHONPATH="$CODE" CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
    python3 -u "$TRAINER" --jobs "$jobs" --no-clock-sync >>"$LOGS/train_$PART.log" 2>&1 </dev/null || { log "$RUN: train FAILED, see $LOGS/train_$PART.log"; exit 1; }
fi
log "$RUN: TRAIN_END"
fail=0
for k in "${todo[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$SCORE_JOBS" ]; do wait -n; done
  ( start=$SECONDS
    if score_one "$k"; then log "$RUN ${k}k: $(cat "$RES/score_$(tag "$k").txt") ($(( SECONDS - start )) s)"
    else log "$RUN ${k}k: score FAILED"; exit 1; fi ) &
done
wait || fail=1
for k in "${todo[@]}"; do [ -s "$RES/score_$(tag "$k").txt" ] || fail=1; done
# The optimizer state of each head stays next to it (the user: "Optimiser state are important").
if [ "$fail" = 0 ]; then rm -rf "$CKPT"; fi
log "$RUN: STEP4_END rc=$fail"
exit "$fail"
