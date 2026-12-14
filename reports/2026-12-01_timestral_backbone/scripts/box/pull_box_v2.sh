#!/bin/bash
# Pull one run of cf#513 from its box to elisa every 10 min, and copy its saves to S3 from the box
# (pull_box.sh of #482 and #489, adapted to the clean code). At each poll:
#   - the files of checkpoints/ that are not .pth (the losses CSV) to $CF/<run>/checkpoints/;
#   - s3_box_copy.py copy: from the box to s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/ the
#     backbone of each stop, the optimizer file of the newest stop and of STOP_K (100k, it stays),
#     then the backbone of each other save; and each head final to .../<run>/heads/. The ETag of
#     each object must equal the ETag of the box file. <run>/s3_box_record.tsv names the files in S3;
#   - the logs to <run>/logs_box/, results/ to <run>/results_box/, the eval folders (all_results.csv,
#     summary.txt, score.log) to <run>/eval/, and from heads/ the head finals, the head losses CSV
#     and the <k>k.done files to <run>/heads/.
# rsync writes each file to a temporary name, then renames it: a cut transfer keeps the old copy.
# The file STOP_FILE (default: $CF/logs/stop_pull_<run>) ends it. SLEEP: the seconds between 2 polls.
# v2 (2026-12-14, a note of the orchestrator): a poll pulls results/, eval/ and heads/ only when the folder exists on
# the box (a box whose heads train on a head box has no heads/), so a "failed" line is always a real failure. When
# the box gives no answer to this test, the poll pulls the 3 folders, and their failures show.
# Round 6 of the runner (the stop at 80k): a second loop of a run needs its own STOP_FILE.
#   RUN=<run> LABEL=<label> ID=<vast id> BOX=root@<ip> BOX_PORT=<port> \
#     setsid -f nohup bash pull_box.sh >> $CF/logs/pull_<run>.log 2>&1 < /dev/null
set -uo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
RUN="${RUN:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"
BOX="${BOX:?}"; BOX_PORT="${BOX_PORT:?}"; MAX_HOURS="${MAX_HOURS:-72}"
STOPS="${STOPS:-10 25 50 75 100}"
S3_ARGS="${S3_ARGS:---card cf-513 --keep-optimizer 100 --every-save --folder checkpoints --heads}"
PY="${PY:-/home/jupyter/rnd/.venv/bin/python3}"  # boto3
H="${BOX_H:-/workspace/cf513}"
SLEEP="${SLEEP:-600}"
STOP_FILE="${STOP_FILE:-$CF/logs/stop_pull_$RUN}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
XS="ssh -p $BOX_PORT $OPTS"
L=$CF/$RUN
log() { echo "$(date -u +%FT%TZ) $*"; }

end=$(( $(date +%s) + MAX_HOURS * 3600 ))
mkdir -p "$L/checkpoints" "$L/logs_box" "$L/results_box" "$L/eval" "$L/heads"
log "start: $RUN from $LABEL ($ID), stops $STOPS, S3 args $S3_ARGS, a poll each $SLEEP s, stop file $STOP_FILE"
while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$STOP_FILE" ]; do
  timeout 1200 rsync -a --exclude='*.pth' -e "$XS" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null \
    || log "pull of checkpoints failed (rc $?)"
  timeout 3600 "$PY" "$HERE/s3_box_copy.py" copy "$RUN" "$BOX" "$BOX_PORT" --stops "$STOPS" \
    --box-h "$H" --record "$L/s3_box_record.tsv" $S3_ARGS || log "S3 copy failed (rc $?); next poll"
  timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null || log "pull of logs failed (rc $?)"
  have=$(timeout 60 $XS -n "$BOX" "cd $H/$RUN && for d in results eval heads; do [ -d \$d ] && echo \$d; done; echo checked" 2> /dev/null)
  grep -q -x checked <<< "$have" || have=$'results\neval\nheads'
  if grep -q -x results <<< "$have"; then
    timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null || log "pull of results failed (rc $?)"
  fi
  if grep -q -x eval <<< "$have"; then
    timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
      -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null || log "pull of eval failed (rc $?)"
  fi
  if grep -q -x heads <<< "$have"; then
    timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' \
      -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed (rc $?)"
  fi
  log "poll: $(ls "$L"/results_box/score_*.txt 2> /dev/null | wc -l) scores, $(ls "$L"/heads/checkpoints/*_final.pth 2> /dev/null | wc -l) heads on elisa, $(wc -l < "$L/s3_box_record.tsv" 2> /dev/null || echo 0) S3 objects"
  sleep "$SLEEP"
done
log "end"
