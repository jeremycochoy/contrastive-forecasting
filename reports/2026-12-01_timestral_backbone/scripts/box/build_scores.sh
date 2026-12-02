#!/bin/bash
# Build results/scores.csv of the report folder of cf#513 from the elisa pull folders ($CF/<run>/eval/):
# score_table.py for each run, one header, LF line ends (csv writes CRLF). It prints the table of each
# run at each stop against the references (#486 resblock head, step4_scores.csv).
#   bash build_scores.sh <report folder>
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
EXP="${1:?}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF="$EXP/../2026-11-28_reconstruction_head/results/step4_scores.csv"
RUNS="${RUNS:-timestral_query_align timestral_query_tau03 timestral_dhf8_align timestral_dhf8_tau03}"
TMP=$(mktemp -d)
for r in $RUNS; do
  echo "######## $r"
  python3 "$HERE/score_table.py" "$CF/$r" "$REF" "$TMP/$r.csv"
done
{ head -n 1 "$TMP/$(echo $RUNS | cut -d' ' -f1).csv"; for r in $RUNS; do tail -n +2 "$TMP/$r.csv"; done; } | tr -d '\r' > "$EXP/results/scores.csv"
rm -rf "$TMP"
echo "$(date -u +%FT%TZ) $EXP/results/scores.csv: $(($(wc -l < "$EXP/results/scores.csv") - 1)) rows"
