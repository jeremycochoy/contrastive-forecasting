#!/bin/bash
# Copy the raw artefacts of timestral_w4096_tau03_sigrege01 (cf#513) from elisa into the results folder of the
# report, for a commit at a stop:
#   1. collect_results.sh of scripts/box (run.env, score.env, the box logs, the S3 record, the eval folders of each
#      score, the losses CSV of the trainer and of each head with gzip -n);
#   2. scores.csv of the run (score_table.py of scripts/box: each stop and context, with the per-term scores);
#   3. the elisa logs of the run (the puller, the Tonk entities) and the runner scripts (waiter, box query).
# No .pth file and no token.
#   bash collect.sh
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
RUN=timestral_w4096_tau03_sigrege01
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/../.." && pwd)"
DEST="$EXP/results/$RUN"
bash "$EXP/scripts/box/collect_results.sh" "$RUN" "$DEST"
python3 "$EXP/scripts/box/score_table.py" "$CF/$RUN" "$EXP/../2026-11-28_reconstruction_head/results/step4_scores.csv" \
  "$DEST/scores.csv" > "$DEST/score_table.txt"
sed -i 's/\r$//' "$DEST/scores.csv"
mkdir -p "$DEST/elisa_logs"
cp -p "$CF/logs/pull_$RUN.log" "$DEST/elisa_logs/"
for f in "$CF"/logs/*cf-513e*.log; do cp -p "$f" "$DEST/elisa_logs/"; done
cp -p "$CF"/runner/wait_sigrege01*.sh "$CF"/runner/query_sigrege01*.sh "$HERE/"
if grep -r -l -E 'hf_[A-Za-z0-9]{20,}' "$DEST" "$HERE"; then echo "ABORT: a token in the files above"; exit 2; fi
echo "$(date -u +%FT%TZ) $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
