#!/bin/bash
# Copy the raw artefacts of one run of cf#513 from the elisa pull folder ($CF/<run>, pull_box.sh) and
# the run folder ($CF/box_train/<run>) to <dest> (results/run1 or results/run2 of the report folder):
#   - run.env and score.env; the box logs (logs/, or LOGS_DIR: the folder of the logs of a later box of the
#     run, so that the logs of the first box stay); the S3 record (s3_box_record.tsv);
#   - for each score: eval/<k>k/<decode>_<sha8>/ all_results.csv, summary.txt and score.log;
#   - the losses CSV of the trainer and of each head, with gzip -n. A .gz file that holds the same
#     CSV stays as it is.
# The files in <dest> change only when the source changed. No .pth file.
#   bash collect_results.sh <run> <dest>
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
RUN="${1:?}"; DEST="${2:?}"
L="$CF/$RUN"
LOGS_DIR="${LOGS_DIR:-logs}"
mkdir -p "$DEST/$LOGS_DIR" "$DEST/eval" "$DEST/heads"
cp -p "$CF/box_train/$RUN/run.env" "$CF/box_train/$RUN/score.env" "$DEST/"
[ -s "$L/s3_box_record.tsv" ] && cp -p "$L/s3_box_record.tsv" "$DEST/"
cp -p "$L"/logs_box/*.log "$DEST/$LOGS_DIR/" 2> /dev/null || true
for d in "$L"/logs_box_*/; do  # the logs of an earlier box of the run (round 3: logs_box_cf-513b)
  [ -d "$d" ] || continue
  mkdir -p "$DEST/logs_${d#"$L"/logs_box_}" && cp -p "$d"*.log "$DEST/logs_${d#"$L"/logs_box_}" 2> /dev/null || true
done
for d in "$L"/eval/*k/*_*/; do
  [ -s "$d/gift_eval_results/summary.txt" ] || continue
  out="$DEST/eval/$(basename "$(dirname "$d")")/$(basename "$d")"
  mkdir -p "$out"
  cp -p "$d/gift_eval_results/all_results.csv" "$d/gift_eval_results/summary.txt" "$d/score.log" "$out/"
done
gz() {  # gzip -n $1 to $2, only when the CSV in $2 is not the same CSV
  [ -e "$2" ] && gzip -dc "$2" | cmp -s - "$1" && return 0
  gzip -n -c "$1" > "$2.tmp" && mv "$2.tmp" "$2"
}
for f in "$L"/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$DEST/$(basename "$f").gz"; done
for f in "$L"/heads/checkpoints/*_losses.csv; do [ -s "$f" ] && gz "$f" "$DEST/heads/$(basename "$f").gz"; done
echo "$(date -u +%FT%TZ) $RUN -> $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
