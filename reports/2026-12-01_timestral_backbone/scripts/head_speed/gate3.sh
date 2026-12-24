#!/bin/bash
# Gate 3 of the head speed round (cf#513): 4 head runs of 2,000 steps on the 2,000 batches of dump_batches.py, in
# order, with the same seed: the old code, the new code, the old code again, and the old code with --compile false
# (other roundings at each step). pair.py then compares the losses. The run starts when the last batch file exists.
#   bash gate3.sh <old code folder> <new code folder> <backbone>      (in the working folder of the box)
set -uo pipefail
OLD=$1 NEW=$2 BACKBONE=$3
until [ -s batches/batches_039.pt ]; do sleep 20; done
mkdir -p out/pair
for run in "old $OLD" "new $NEW" "old2 $OLD" "old_eager $OLD --compile false"; do
  set -- $run; label=$1 code=$2; shift 2
  python3 scripts/head_run.py "$code" "$BACKBONE" batches --files 40 --steps 2000 --skip 20 --save-dir "out/pair/$label" \
    --label "gate 3 $label" --out out/pair_runs.jsonl -- --covariates "$@" > "out/pair/$label.log" 2>&1
  echo "$(date -u +%FT%TZ) $label rc $?"
done
