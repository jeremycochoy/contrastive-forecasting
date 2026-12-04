#!/bin/bash
# Copy the raw artefacts of timestral_w4096_tau03_sigrege01 (cf#513) from elisa into the results folder of the
# report, for a commit at a stop:
#   1. collect_results.sh of scripts/box (run.env, score.env, the box logs, the S3 record, the eval folders of each
#      score, the losses CSV of the trainer and of each head with gzip -n);
#   2. scores.csv of the run (score_table.py of scripts/box: each stop and context, with the per-term scores);
#   3. loss_parts.txt: the weighted loss parts of the run and of the reference over the same step ranges
#      (loss_parts.py, with the committed losses CSVs of the reference in results/run6/);
#   4. stop_<k>k.md for each stop with a score: the tables of the PR comment of the stop (stop_table.py);
#   5. score_code_check.txt and .diff: the score code at 76227923, 0ea3a758 and fc028619 (score_code_check.sh);
#   6. the elisa logs of the run (the puller, the box checks) and the runner scripts (waiter, box query).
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
mapfile -t new_csv < <(ls "$CF/$RUN"/checkpoints/"$RUN"_losses.csv "$CF/$RUN"/checkpoints/"$RUN"_r[0-9]*_losses.csv 2> /dev/null)
python3 "$HERE/loss_parts.py" "${new_csv[@]}" --ref "$EXP/results/run6/timestral_w4096_tau03_losses.csv.gz" \
  "$EXP/results/run6/timestral_w4096_tau03_r2_losses.csv.gz" --out "$DEST/loss_parts.txt" > /dev/null
for k in 10 25 50 75 100 125 150 166; do
  ls "$CF/$RUN/eval/${k}k"/b4_*/gift_eval_results/summary.txt > /dev/null 2>&1 && python3 "$HERE/stop_table.py" "$k" > "$DEST/stop_${k}k.md"
done
bash "$HERE/score_code_check.sh" "$(git -C "$HERE" rev-parse --show-toplevel)" "$DEST/score_code_check" > /dev/null
mkdir -p "$DEST/elisa_logs"
cp -p "$CF/logs/pull_$RUN.log" "$DEST/elisa_logs/"
for f in "$CF"/logs/*cf-513e*.log; do cp -p "$f" "$DEST/elisa_logs/"; done
cp -p "$CF"/runner/wait_sigrege01*.sh "$CF"/runner/query_sigrege01*.sh "$HERE/"
if grep -r -l -E 'hf_[A-Za-z0-9]{20,}' "$DEST" "$HERE"; then echo "ABORT: a token in the files above"; exit 2; fi
echo "$(date -u +%FT%TZ) $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
