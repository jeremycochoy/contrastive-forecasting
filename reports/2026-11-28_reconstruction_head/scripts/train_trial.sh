#!/bin/bash
# Train the heads of the trial of #486 in one process: 5 variations x 3 head
# seeds on the trial backbone. They read one data stream and share one backbone
# pass a step, with TF32 on. The settings are those of the control head of #425
# (make_jobs.py).
#
# Then the speed probe: PROBE_STEPS steps of the control head, alone on the
# same GPU. So the two speeds come from one machine. Its folder is probe_sync:
# the probe of commit 29a4a81f (the folder probe) did not wait for the GPU.
#
# A second start trains only the heads with no final file. The first lines of
# the log give the peak GPU memory ("peak X GiB allocated").
#
# Usage:     GPU=1 bash train_trial.sh
# A dry run: DEVICE=cpu STEPS=4 BATCH=8 BASE=<folder> bash train_trial.sh
# Settings:  trial_env.sh, and
#   BATCH=256         the windows of one step
#   EXTRA=""          more flags for each job
#   PROBE_STEPS=500   0: no speed probe
#   VRAM_MIB=5500     the free GPU memory that the 15 heads wait for, at most VRAM_WAIT s
#   PROBE_VRAM_MIB=6500  the same for the probe: the control head reserves 4.9 GiB
#   TOKEN_FILE=none   the file of the Hugging Face token of the stream. none: the
#                     stream reads the Hub with no token
#   STREAM_LOCK       one training reads the stream at a time
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/trial_env.sh"
BATCH="${BATCH:-256}"
EXTRA="${EXTRA:-}"
PROBE_STEPS="${PROBE_STEPS:-500}"
VRAM_MIB="${VRAM_MIB:-5500}"
PROBE_VRAM_MIB="${PROBE_VRAM_MIB:-6500}"
VRAM_WAIT="${VRAM_WAIT:-7200}"
TOKEN_FILE="${TOKEN_FILE:-none}"
STREAM_LOCK="${STREAM_LOCK:-$BASE/stream.lock}"
TRAINER="$CODE/reports/2026-10-10_frequency_family_head/scripts/train_heads_tf32.py"

wait_vram(){
  local start=$SECONDS free
  [ "$DEVICE" = cuda ] || return 0
  while :; do
    free=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)
    [ "${free:-0}" -ge "$VRAM_MIB" ] && return 0
    (( SECONDS - start < VRAM_WAIT )) || { log "ABORT: GPU $GPU has $free MiB free after $VRAM_WAIT s"; return 1; }
    (( (SECONDS - start) % 600 < 30 )) && log "waiting: GPU $GPU has $free MiB free, the start needs $VRAM_MIB"
    sleep 30
  done
}

# The jobs of a list of variations and seeds, trained in one process.
train(){  # <heads folder> <steps> <variations> <seeds> <log name> [more make_jobs.py flags]
  local dir="$1" steps="$2" jobs="$LOGS/$5.jsonl" out="$LOGS/$5.log" visible="$GPU" rc
  python3 "$HERE/make_jobs.py" --heads "$dir" --out "$jobs.new" --backbone "$NAME=$BB" \
    --steps "$steps" --variations "$3" --seeds "$4" --batch-size "$BATCH" \
    --device "$DEVICE" --shape "$SHAPE" --extra "$EXTRA" "${@:6}" || return 1
  [ -s "$jobs.new" ] || { rm -f "$jobs.new"; log "SKIP $5: each head has its final file"; return 0; }
  mv "$jobs.new" "$jobs"
  wait_vram || return 1
  [ "$DEVICE" = cuda ] || visible=""
  log "train $5: $(grep -c . "$jobs") heads, $steps steps, $DEVICE $visible, code $CODE -> $out"
  env "${TOKEN_ENV[@]}" PYTHONPATH="$CODE" CUDA_VISIBLE_DEVICES="$visible" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
    python3 -u "$TRAINER" --jobs "$jobs" >>"$out" 2>&1 </dev/null
  rc=$?
  log "train $5: rc=$rc"
  return "$rc"
}

check_backbone || exit 2
if [ "$TOKEN_FILE" = none ]; then
  # The machine can hold a token in the environment, or a cached token that the
  # Hub client takes. An empty variable gives a request with an empty token.
  TOKEN_ENV=(-u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1)
else
  [ -s "$TOKEN_FILE" ] || { log "ABORT: no token file at $TOKEN_FILE"; exit 2; }
  TOKEN_ENV=(HF_TOKEN="$(cat "$TOKEN_FILE")" HUGGING_FACE_HUB_TOKEN="$(cat "$TOKEN_FILE")")
fi
[ -f "$TRAINER" ] || { log "ABORT: no trainer at $TRAINER"; exit 2; }
mkdir -p "$HEADS" "$RES" "$LOGS" || exit 2
exec 9>>"$STREAM_LOCK"
flock -n 9 || { log "ABORT: another training reads the stream ($STREAM_LOCK)"; exit 2; }
rc=0
train "$HEADS" "$STEPS" "$VARIATIONS" "$SEEDS" train || rc=1
for tag in $(trial_tags); do
  [ -s "$HEADS/$tag/qhead_${tag}_final.pth" ] || { log "no final head: $tag"; rc=1; }
done
if [ "$PROBE_STEPS" -gt 0 ]; then
  VRAM_MIB="$PROBE_VRAM_MIB" train "$PROBE" "$PROBE_STEPS" control 20260722 probe --save-every 1000000 --log-every 100 || rc=1
fi
log "TRAIN_END rc=$rc"
exit "$rc"
