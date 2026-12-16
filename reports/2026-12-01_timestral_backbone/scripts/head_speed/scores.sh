#!/bin/bash
# The 2 GIFT-Eval scores of one head (B4 with the full context, and with --context 1024) with score.py of the old code
# and of the new code (cf#513, the head speed round). With "multivariate" (round 2), the scores of --mode multivariate.
# Their configurations with one variate and no covariate copy the rows of the univariate scores of the same code and
# context, when out/score has them.
#   bash scores.sh <old code folder> <new code folder> <backbone> <head> <GIFT-Eval data> [multivariate]
set -uo pipefail
OLD=$1 NEW=$2 BACKBONE=$3 HEAD=$4 DATA=$5 MODE=${6:-univariate}
mkdir -p out/score
for code in "old $OLD" "new $NEW"; do
  set -- $code; label=$1 folder=$2
  for context in full 1024; do
    flag=(); [ "$context" = full ] || flag=(--context "$context")
    out="out/score/${label}_$context" tag=""
    if [ "$MODE" = multivariate ]; then
      flag+=(--mode multivariate)
      [ -f "$out/all_results.csv" ] && flag+=(--copy-from "$out/all_results.csv")
      out="${out}_multivariate" tag=" multivariate"
    fi
    start=$(date +%s)
    python3 "$folder/score.py" --backbone "$BACKBONE" --head "$HEAD" "${flag[@]}" --data "$DATA" \
      --out "$out" > "$out.log" 2>&1
    echo "$(date -u +%FT%TZ) $label $context$tag rc $? $(( $(date +%s) - start )) s"
  done
done
