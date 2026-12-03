#!/bin/bash
# The first-save check of a run of 4,096 values of cf#513 (run brief of round 4; Sol, PR comment of round 6). It runs
# on the box, next to the trainer:
#   1. The backbone and the optimizer file of the save load (torch.load on the CPU): the step of the save.
#   2. A short head for this check only: train_head.py, 200 steps of 64 rows (the Hub stream with the token of the
#      box). It is not the head of a stop.
#   3. raw_b4_check.py: score.py on the 97 configurations with that head, with the context of the window of the
#      backbone (4,096 values) and with --context 1024. It reads each raw B4 forecast before score.py:250 replaces
#      NaN and inf with 0.
# The scores of this check are not scores of the run (a head of 200 steps). The token goes to no log. For a test of
# the script: HEAD_STEPS (default 200) and CONFIGS (a pattern of score.py --configs, default all 97).
#   [HEAD_STEPS=200] [CONFIGS=<pattern>] bash first_save_check.sh <code folder> <save> <out folder>
set -uo pipefail
CODE="${1:?}"; SAVE="${2:?}"; OUT="${3:?}"
TOKEN_FILE="${TOKEN_FILE:-/root/.cf513_hf_token}"
GIFT_EVAL="${GIFT_EVAL:-/workspace/gift-eval-data}"
HEAD_STEPS="${HEAD_STEPS:-200}"; CONFIGS="${CONFIGS:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/first_save_check.txt") 2>&1
log() { echo "$(date -u +%FT%TZ) $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "$TOKEN_FILE" ]; then HF_TOKEN=$(cat "$TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
log "first-save check: code $CODE, save $SAVE"
log "1. load: $(python3 -c "
import sys, torch
m = torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print(f'{len(m)} tensors in the backbone; optimizer file: step {s[\"step\"]}, {len(s[\"optimizer_state_dict\"][\"state\"])} parameter states')
" "$SAVE" "${SAVE%.pth}_optimizer.pth" 2>&1 | tail -n 1)"
name=$(basename "$SAVE" .pth)
log "2. short head: train_head.py --steps $HEAD_STEPS --batch-size 64"
(cd "$OUT" && python3 "$CODE/train_head.py" --backbone "$SAVE" --steps "$HEAD_STEPS" --batch-size 64 --log-every 50 \
  --save-every 1000000 --save-dir "$OUT/head" > "$OUT/head.log" 2>&1)
log "   exit code $?; $(grep -E '^\[ *[0-9]+\]' "$OUT/head.log" | tail -n 1)"
head=$(ls -t "$OUT"/head/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
[ -n "$head" ] || { log "FIRST-SAVE CHECK: FAIL no head"; exit 1; }
for c in full 1024; do
  flag=""; [ "$c" = full ] || flag="--context $c"
  [ -n "$CONFIGS" ] && flag="$flag --configs $CONFIGS"
  log "3. raw B4, context $c"
  (cd "$OUT" && OMP_NUM_THREADS=4 GIFT_EVAL=$GIFT_EVAL python3 "$HERE/raw_b4_check.py" --code "$CODE" -- \
    --backbone "$SAVE" --head "$head" $flag --out "$OUT/raw_$c" > "$OUT/raw_$c.log" 2>&1)
  log "   exit code $?"
  sed 's/^/   /' "$OUT/raw_$c/raw_check.txt" 2> /dev/null || log "   no raw_check.txt"
done
if grep -q "RAW CHECK: PASS" "$OUT/raw_full/raw_check.txt" 2> /dev/null \
   && grep -q "RAW CHECK: PASS" "$OUT/raw_1024/raw_check.txt" 2> /dev/null; then
  log "FIRST-SAVE CHECK: PASS"
else
  log "FIRST-SAVE CHECK: FAIL"
fi
