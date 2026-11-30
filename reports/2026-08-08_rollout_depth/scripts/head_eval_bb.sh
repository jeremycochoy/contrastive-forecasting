#!/bin/bash
# #373 — one head and one GIFT-Eval on an EXPLICIT backbone path.
#
# `stop_k.sh` resolves its backbone from (cell, k, stop) through
# cell_paths.sh. The review gaps need heads on backbones that no (cell, k)
# names: a PUBLISHED parent checkpoint, and a second backbone seed. Rather
# than teach cell_paths.sh about them, this takes the path.
#
# Everything else is stop_k.sh's, unchanged and on purpose: same head
# trainer, same 15,000 steps, same head seed 20260722, same --grad-clip 1.0,
# same ARCH lists, same 97-config B4 GIFT-Eval on elisa's cores. The whole
# point of gap 1 is that only the BACKBONE differs from a run of this study.
#
# Usage: head_eval_bb.sh <tag> <backbone .pth> <student|teacher> [head steps]
#
# #425 adds these knobs. Unset, each one keeps the B4 forecast as it was.
#   CF_RECONSTRUCTION=encoder  the head decodes each encoder latent into the
#                              values of its own patch, and the eval scores
#                              that reconstruction of the true horizon
#                              (strategy R). The tag must end in `_recon`.
#                              For a copy of Moirai (a checkpoint with a
#                              value head), the head trainer and the eval
#                              read the output of the transformer: the
#                              latent that the value head reads.
#   HEAD_SAVE_EVERY            the head snapshot interval (default 5000).
#   HEAD_LOG_EVERY             the steps between two log lines of the head
#                              trainer (default 500). A short probe of a
#                              wave sets it lower, to read a step rate.
#   CF_SKIP_EVAL=1             train the head, then stop before the eval.
#   CF_HEAD_ARGV_TO=<file>     add the flags of the head trainer to <file>, as
#                              one JSON line, and stop. A shared trainer
#                              (`train_forecasting_heads_shared.py`) then
#                              trains this head with others on one data
#                              stream. A head that exists adds no line.
#   CF_HEAD_BLOCK_SIZES=16,32,64,128
#                              a bank of output layers by block size on the
#                              trunk of the transformer head (--head-block-sizes):
#                              head P decodes P / 16 rolled latents together.
#                              The tag must end in `_ff_blocks`.
#   CF_HEAD_BLOCK_TRUNKS=separate
#                              with CF_HEAD_BLOCK_SIZES: one full head per
#                              block size, with no shared trunk
#                              (--head-block-trunks). The tag must end in
#                              `_ff_blocks_sep`.
#   CF_HEAD_ARCH=linear        the head is one linear map from each encoder
#                              latent to the quantiles of the values of its
#                              patch, in place of the transformer head. Each
#                              other setting stays. A reconstruction head
#                              only, and the tag must end in `_recon_lin`.
#
# The frequency family (`src/freq_family.py`) adds these knobs. Unset, the
# head is the standard head, as before.
#   CF_FREQ_FAMILY=shared|heads  the head is a family of forecast decoders,
#                              selected by the frequency of each series.
#                              `shared`: one head body with one output layer
#                              for each member. `heads`: one complete head
#                              for each member. Each other flag of the head
#                              stays. The eval reads the family from the
#                              head file and scores it under B4.
#   CF_FREQ_FAMILY_RULE=strict|draw  the member that a row trains (default
#                              strict): the member that scores its
#                              frequency, or a draw in the training range of
#                              its frequency.
#   CF_FREQ_FAMILY_MEMBERS=<list>  the member keys, as a comma list. Unset:
#                              the 4 members of the trainer.
# The tag must end in `_ff_<body>_<rule>`, and in `_m<keys with ->` after it
# for a member list (`_ff_shared_strict_m16`).
set -uo pipefail

TAG="${1:?usage: head_eval_bb.sh <tag> <backbone> <student|teacher> [steps]}"
BB="${2:?backbone .pth}"
ENC="${3:?student|teacher}"
HEAD_STEPS="${4:-15000}"
case "$ENC" in student|teacher) ;; *) echo "ABORT: bad encoder '$ENC'" >&2; exit 2;; esac
[ -f "$BB" ] || { echo "ABORT: no backbone at $BB" >&2; exit 3; }

# A forecast head and a reconstruction head of one checkpoint must never
# share a head file or a score file, so the tag names the mode. The two
# reconstruction heads of one checkpoint must not share one either, so the
# tag also names a linear head.
RECON="${CF_RECONSTRUCTION:-}"
HEAD_ARCH="${CF_HEAD_ARCH:-transformer}"
RECON_ARGS=(); EVAL_MODE="${EVAL_STRATEGY:-B4}"
case "$HEAD_ARCH" in
  transformer)
    RECON_SUFFIX=_recon
    ARCH_ARGS=(--head-arch transformer --head-num-layers 2 --head-nhead 8
               --head-ffn-mult 4.0 --head-causal true --head-train-input e_then_f
               --head-dropout 0.1) ;;
  linear)
    RECON_SUFFIX=_recon_lin
    ARCH_ARGS=(--head-arch linear)
    [ "$RECON" = encoder ] || {
      echo "ABORT: CF_HEAD_ARCH=linear needs CF_RECONSTRUCTION=encoder" >&2; exit 2; } ;;
  *) echo "ABORT: CF_HEAD_ARCH=$HEAD_ARCH. Use transformer or linear." >&2; exit 2 ;;
esac
case "$RECON" in
  "") ;;
  encoder)
    case "$TAG" in *"$RECON_SUFFIX") ;; *)
      echo "ABORT: CF_RECONSTRUCTION=encoder with the $HEAD_ARCH head needs a tag that ends in $RECON_SUFFIX, not $TAG" >&2
      exit 2 ;; esac
    RECON_ARGS=(--reconstruction encoder); EVAL_MODE=R ;;
  *) echo "ABORT: CF_RECONSTRUCTION=$RECON. The one mode is encoder." >&2; exit 2 ;;
esac
# The head in the log lines: nothing for the B4 head, as before.
ARCH_NOTE=""; [ "$HEAD_ARCH" = transformer ] || ARCH_NOTE=" head-arch=$HEAD_ARCH"

# A family head and a standard head of one checkpoint must never share a
# head file or a score file, so the tag names the family: its body, its
# rule, and a member list of its own. A rule or a member list with no
# family would train a standard head with no error, so the script refuses.
FAMILY="${CF_FREQ_FAMILY:-}"
FAMILY_RULE="${CF_FREQ_FAMILY_RULE:-}"
FAMILY_MEMBERS="${CF_FREQ_FAMILY_MEMBERS:-}"
FAMILY_ARGS=(); FAMILY_NOTE=""
if [ -z "$FAMILY" ]; then
  [ -z "$FAMILY_RULE$FAMILY_MEMBERS" ] || {
    echo "ABORT: CF_FREQ_FAMILY_RULE and CF_FREQ_FAMILY_MEMBERS need CF_FREQ_FAMILY" >&2; exit 2; }
else
  case "$FAMILY" in shared|heads) ;; *)
    echo "ABORT: CF_FREQ_FAMILY=$FAMILY. Use shared or heads." >&2; exit 2 ;; esac
  FAMILY_RULE="${FAMILY_RULE:-strict}"
  case "$FAMILY_RULE" in strict|draw) ;; *)
    echo "ABORT: CF_FREQ_FAMILY_RULE=$FAMILY_RULE. Use strict or draw." >&2; exit 2 ;; esac
  [ -z "$RECON" ] || {
    echo "ABORT: a frequency family is a forecast head. Unset CF_RECONSTRUCTION." >&2; exit 2; }
  FAMILY_SUFFIX="_ff_${FAMILY}_${FAMILY_RULE}"
  FAMILY_ARGS=(--freq-family "$FAMILY" --freq-family-rule "$FAMILY_RULE")
  if [ -n "$FAMILY_MEMBERS" ]; then
    FAMILY_SUFFIX="${FAMILY_SUFFIX}_m${FAMILY_MEMBERS//,/-}"
    FAMILY_ARGS+=(--freq-family-members "$FAMILY_MEMBERS")
  fi
  case "$TAG" in *"$FAMILY_SUFFIX") ;; *)
    echo "ABORT: this frequency family needs a tag that ends in $FAMILY_SUFFIX, not $TAG" >&2
    exit 2 ;; esac
  FAMILY_NOTE=" freq-family=${FAMILY_SUFFIX#_ff_}"
fi

# A bank of output layers by block size (--head-block-sizes). It is a forecast
# head of its own kind, so it takes no family and no reconstruction.
# CF_HEAD_BLOCK_TRUNKS=separate gives each block size a trunk of its own
# (--head-block-trunks), under a tag of its own.
BLOCK_ARGS=(); BLOCK_NOTE=""
BLOCK_TRUNKS="${CF_HEAD_BLOCK_TRUNKS:-shared}"
case "$BLOCK_TRUNKS" in shared) BLOCK_SUFFIX=_ff_blocks ;; separate) BLOCK_SUFFIX=_ff_blocks_sep ;; *)
  echo "ABORT: CF_HEAD_BLOCK_TRUNKS is shared or separate, not $BLOCK_TRUNKS" >&2; exit 2 ;; esac
[ "$BLOCK_TRUNKS" = shared ] || [ -n "${CF_HEAD_BLOCK_SIZES:-}" ] || {
  echo "ABORT: CF_HEAD_BLOCK_TRUNKS=$BLOCK_TRUNKS needs CF_HEAD_BLOCK_SIZES." >&2; exit 2; }
if [ -n "${CF_HEAD_BLOCK_SIZES:-}" ]; then
  [ -z "$FAMILY$RECON" ] || {
    echo "ABORT: CF_HEAD_BLOCK_SIZES takes no CF_FREQ_FAMILY and no CF_RECONSTRUCTION." >&2; exit 2; }
  case "$TAG" in *"$BLOCK_SUFFIX") ;; *)
    echo "ABORT: a block-size head with $BLOCK_TRUNKS trunks needs a tag that ends in $BLOCK_SUFFIX, not $TAG" >&2; exit 2 ;; esac
  BLOCK_ARGS=(--head-block-sizes "$CF_HEAD_BLOCK_SIZES")
  BLOCK_NOTE=" head-block-sizes=$CF_HEAD_BLOCK_SIZES"
  if [ "$BLOCK_TRUNKS" = separate ]; then
    BLOCK_ARGS+=(--head-block-trunks separate)
    BLOCK_NOTE="$BLOCK_NOTE head-block-trunks=separate"
  fi
fi

HEAD_SEED="${HEAD_SEED:-20260722}"

# The backbone stop, in thousands, for the eval's log lines only. #373 runs
# every head of this script on a bb40k backbone, so 40 keeps its logs
# unchanged. #401 puts heads on 40k, 100k and 200k stops, and a wrong label
# in `results/stops.log` misnames the number a report reads.
CF_STOP_K="${CF_STOP_K:-40}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WT="${WT:-/home/jupyter/wt-cf-373-train}"
# Which study's directory takes the head log and the score file. Same rule as
# run_leg_k.sh: a study that reuses this script keeps its own artefacts in its
# own results/. #401 reuses this head and this eval on its own backbones and
# points it at its own directory. Unset, this is #373's own directory,
# unchanged.
#
# CF_RESULTS names that results directory OUTRIGHT, for a caller whose
# results do not sit at `<study>/results` — #401's trial runs write to
# `<study>/results/trial`, and a score file that landed one level up would be
# collected as a real one. #404 sets it to its own results/.
RES="${CF_RESULTS:-${CF_STUDY_DIR:-$WT/reports/2026-08-08_rollout_depth}/results}"
mkdir -p "$RES"
. "$HERE/cell_paths.sh"
. "$HERE/gpu_gate.sh"
# The backbone shape both this script and eval_local.sh build to. One file,
# because a card that trains another width must move both together (#412).
. "$HERE/bb_shape.sh"

OUT="$CF373_ROOT/eval/$TAG"
SCORE_OUT="$RES/score_${TAG}.txt"
HEAD_NAME="qhead_${TAG}_s${HEAD_SEED}"
HEAD_CKPT="$OUT/${HEAD_NAME}_final.pth"
LOG="$OUT/stop.log"
mkdir -p "$OUT"

HEAD_TRAIN="$WT/experiments/2026-04-13_gift-eval/scripts/train_forecasting_head.py"
[ -f "$HEAD_TRAIN" ] || { echo "ABORT: no head trainer at $HEAD_TRAIN" >&2; exit 2; }
export PYTHONPATH="$WT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GIFT_EVAL="${GIFT_EVAL:-$HOME/workspaces/gift-eval-data}"
export HF_TOKEN="$(cat "$WT/experiments/hf_token.txt" 2>/dev/null)"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
# An empty token file: no token, and the reads of the Hub are anonymous (#489).
[ -f "$WT/experiments/hf_token.txt" ] || { echo "ABORT: no Hugging Face token file in $WT/experiments" >&2; exit 2; }

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*" | tee -a "$LOG" "$RES/stops.log"; }

if [ -s "$SCORE_OUT" ]; then
  log "SKIP — already scored $(cat "$SCORE_OUT")"; exit 0
fi

# stop_k.sh's list. The three shape flags come from `bb_shape.sh` and are its
# values unless a caller replaces them, so every published run of this script
# reproduces (#412).
ARCH_HEAD=(--t-raw 4096 --n-channels 1 "${BB_SHAPE[@]}"
           --encoder-type gru
           --rev-norm-kind ewma --rev-norm-span 128
           --freq-emb-dim 3 --seasonality-emb-dim 3)

head_vram_gate(){ # <gpu index>
  local gpu="$1" need="${HEAD_VRAM_MIB:-7000}" waited=0 free
  local lock="${GPU_GATE_LOCKDIR:-/tmp}/cf373_head_gpu${gpu}.lock"
  : >>"$lock" 2>/dev/null || true
  exec 7>>"$lock" || return 0
  # How long this head waits for the card. The default is a day, unchanged.
  #
  # It is a ceiling, not a budget: a caller that queues a short head behind a
  # long one must raise it. #401 puts three 30,000-step control heads behind
  # 540,000 steps of phase-2 cells, which is 22 h of training, and `flock` is
  # not first-in-first-out. A control head could therefore wait out the day
  # and abort with no score and no cause a reader could see.
  flock -w "${HEAD_LOCK_TIMEOUT:-86400}" 7 || {
    log "timed out after ${HEAD_LOCK_TIMEOUT:-86400}s waiting for the head lock"
    return 1; }
  while :; do
    free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free \
             --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [ -n "$free" ] || return 0
    [ "$free" -ge "$need" ] && break
    if [ "$waited" -ge "${HEAD_VRAM_TIMEOUT:-14400}" ]; then
      log "TIMEOUT after ${waited}s: GPU $gpu has ${free} MiB free, need ${need}"
      return 1
    fi
    [ $(( waited % 600 )) -eq 0 ] && \
      log "waiting for VRAM on GPU $gpu: ${free} MiB free, need ${need}"
    sleep 30; waited=$(( waited + 30 ))
  done
  [ "$waited" -gt 0 ] && log "GPU $gpu has ${free} MiB free after ${waited}s"
  return 0
}

HEAD_ARGS=(--backbone-path "$BB"
           --encoder-source "$ENC"
           --device cuda
           --quantile-head --grad-clip 1.0
           --forecast-len 16 --batch-size 256 --lr 1e-3
           --total-steps "$HEAD_STEPS" --save-every "${HEAD_SAVE_EVERY:-5000}"
           --log-every "${HEAD_LOG_EVERY:-500}"
           --save-dir "$OUT" --run-name "$HEAD_NAME" --seed "$HEAD_SEED"
           --hf-repo jeremycochoy/gift-pretrain-full-4096 --hf-path small_v1
           "${ARCH_ARGS[@]}" "${RECON_ARGS[@]}"
           "${ARCH_HEAD[@]}" "${FAMILY_ARGS[@]}" "${BLOCK_ARGS[@]}")

if [ -n "${CF_HEAD_ARGV_TO:-}" ]; then
  if [ -f "$HEAD_CKPT" ]; then
    log "head argv SKIP (final exists)"; exit 0
  fi
  python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' \
    "${HEAD_ARGS[@]}" >>"$CF_HEAD_ARGV_TO" || exit 1
  log "head argv -> $CF_HEAD_ARGV_TO${RECON:+ reconstruction=$RECON}$ARCH_NOTE$FAMILY_NOTE$BLOCK_NOTE"
  exit 0
fi

if [ ! -f "$HEAD_CKPT" ]; then
  BB_GPU="${BB_GPU:-0}"
  gpu_gate "$BB_GPU" || { log "ABORT: GPU $BB_GPU never came free"; exit 1; }
  head_vram_gate "$BB_GPU" || { log "ABORT: not enough VRAM on GPU $BB_GPU"; exit 1; }
  log "head-train start enc=$ENC steps=$HEAD_STEPS seed=$HEAD_SEED gpu=$BB_GPU bb=$(basename "$BB")${RECON:+ reconstruction=$RECON}$ARCH_NOTE$FAMILY_NOTE"
  CUDA_VISIBLE_DEVICES="$BB_GPU" python3 -u "$HEAD_TRAIN" "${HEAD_ARGS[@]}" \
    >>"$LOG" 2>&1
  rc=$?
  log "head-train rc=$rc"
  [ $rc -eq 0 ] || exit $rc
  # Release both device claims before the CPU eval. See stop_k.sh.
  exec 9>&- 2>/dev/null || true
  exec 7>&- 2>/dev/null || true
else
  log "head-train SKIP (final exists)"
fi

if [ -n "${CF_SKIP_EVAL:-}" ]; then
  log "eval SKIP (CF_SKIP_EVAL): the head is at $HEAD_CKPT"; exit 0
fi

log "eval start (97 configs, $EVAL_MODE, forecast-len 16, ${EVAL_DEVICE:-cpu})"
EVAL_STRATEGY="$EVAL_MODE" \
bash "$HERE/eval_local.sh" "$TAG" "$CF_STOP_K" "$ENC" "$BB" "$HEAD_CKPT" \
  "$OUT" "$SCORE_OUT" >>"$LOG" 2>&1
rc=$?
log "eval rc=$rc"
[ $rc -eq 0 ] || exit $rc
log "DONE — GM-Relative MASE $(cat "$SCORE_OUT")"
