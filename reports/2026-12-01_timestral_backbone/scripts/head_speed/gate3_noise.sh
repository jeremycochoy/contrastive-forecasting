#!/bin/bash
# Gate 3 of the head speed round (cf#513), the noise control: the old code and the new code each run 2 more times on
# the 2,000 batches of gate 3, with a relative noise of 1e-4 in the weights of the head at its init (seeds 1 and 2,
# the same for the 2 codes). Start it after final.sh. pair.py then compares the 3 runs of each code.
#   bash gate3_noise.sh <old code folder> <new code folder> <backbone>      (in the working folder of the box)
set -uo pipefail
OLD=$1 NEW=$2 BACKBONE=$3
for seed in 1 2; do
  for run in "old_n$seed $OLD" "new_n$seed $NEW"; do
    set -- $run; label=$1 code=$2
    python3 scripts/head_run.py "$code" "$BACKBONE" batches --files 40 --steps 2000 --skip 20 --noise 1e-4 \
      --noise-seed "$seed" --save-dir "out/pair/$label" --label "gate 3 $label" --out out/pair_runs.jsonl \
      -- --covariates > "out/pair/$label.log" 2>&1
    echo "$(date -u +%FT%TZ) $label rc $?"
  done
done
