#!/bin/bash
# The last runs of the head speed round (cf#513), after gate3.sh: the new code on the 2,000 batches of gate 3, its
# gate dumps and its GPU tests, then the step times of the old and of the new code (2 runs each, in turns, with the
# batches of one file in memory), and the time of the B4 passes of each code.
#   bash final.sh <old code folder> <new code folder> <label of the new code> <backbone> <synthetic backbone> <head>
set -uo pipefail
OLD=$1 NEW=$2 LABEL=$3 BACKBONE=$4 B4_BACKBONE=$5 B4_HEAD=$6
while pgrep -f "scripts/gate3.sh" > /dev/null; do sleep 20; done
python3 scripts/head_run.py "$NEW" "$BACKBONE" batches --files 40 --steps 2000 --skip 20 --save-dir "out/pair/$LABEL" \
  --label "gate 3 $LABEL" --out out/pair_runs.jsonl -- --covariates > "out/pair/$LABEL.log" 2>&1
echo "$(date -u +%FT%TZ) gate 3 $LABEL rc $?"
for dtype in fp32 as-trained; do
  python3 scripts/gates.py dump "$NEW" "$BACKBONE" batches --dtype "$dtype" --out "out/gates/${LABEL}_$dtype.pt" \
    -- --covariates > "out/gates/${LABEL}_$dtype.log" 2>&1
  echo "$(date -u +%FT%TZ) gates $LABEL $dtype rc $?"
done
(cd "$NEW" && python3 -m pytest tests/test_kernels.py tests/test_timestral_blocks.py tests/test_timestral.py \
  tests/test_speed.py -q -p no:cacheprovider > "../out/${LABEL}_gpu_tests.log" 2>&1; echo "$(date -u +%FT%TZ) GPU tests rc $?")
while pgrep -f "scripts/scores.sh" > /dev/null; do sleep 20; done
for turn in 1 2; do
  for code in "old $OLD" "new $NEW"; do
    set -- $code
    python3 scripts/head_run.py "$2" "$BACKBONE" batches --files 1 --steps 120 --skip 20 --label "speed $1 $turn" \
      --out out/speed.jsonl -- --covariates > "out/speed_$1_$turn.log" 2>&1
    echo "$(date -u +%FT%TZ) speed $1 $turn rc $?"
    python3 scripts/b4_time.py "$2" "$B4_BACKBONE" "$B4_HEAD" --label "$1 $turn" --out out/b4.jsonl \
      > "out/b4_$1_$turn.log" 2>&1
    echo "$(date -u +%FT%TZ) b4 $1 $turn rc $?"
  done
done
