#!/bin/bash
# The 2 GIFT-Eval scores of one head (B4 with the full context, and with --context 1024) with score.py of the old code
# and of the new code (cf#513, the head speed round).
#   bash scores.sh <old code folder> <new code folder> <backbone> <head> <GIFT-Eval data>   (in the working folder)
set -uo pipefail
OLD=$1 NEW=$2 BACKBONE=$3 HEAD=$4 DATA=$5
mkdir -p out/score
for code in "old $OLD" "new $NEW"; do
  set -- $code; label=$1 folder=$2
  for context in full 1024; do
    flag=(); [ "$context" = full ] || flag=(--context "$context")
    start=$(date +%s)
    python3 "$folder/score.py" --backbone "$BACKBONE" --head "$HEAD" "${flag[@]}" --data "$DATA" \
      --out "out/score/${label}_$context" > "out/score/${label}_$context.log" 2>&1
    echo "$(date -u +%FT%TZ) $label $context rc $? $(( $(date +%s) - start )) s"
  done
done
