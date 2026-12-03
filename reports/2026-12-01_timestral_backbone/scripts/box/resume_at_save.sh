#!/bin/bash
# Resume a run of cf#513 on its box from the save where stop_at.sh stopped it (round 3: the start with
# the Hub token). Run it after set_stop_k.sh STOP_K=<k> and the stop of the trainer at that save.
#   1. The stop file exists, and no trainer of the run runs on the box.
#   2. The pair (backbone and optimizer file) goes to S3 (s3_box_copy.py copy, the keep list of the
#      puller: no optimizer file of the list leaves S3), then it loads from S3 (s3_pair_check.py).
#   3. STOP_K goes back to 100 (set_stop_k.sh), the stop file goes away, and supervise.sh starts: it
#      resumes from the newest whole save (this pair) with the run.sh of the run folder.
#   4. It waits (at most 10 min) for the line "resumed <save> at step <k>000" in train.log.
#   BOX=root@<ip> BOX_PORT=<port> RUN=<run> K=<save, thousands> STEM=<file stem> KEEP=<keep list> bash resume_at_save.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; RUN="${RUN:?}"; K="${K:?}"; STEM="${STEM:-$RUN}"; KEEP="${KEEP:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
CODE="${CODE:-$CF/code_1080cb66}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 120 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
R=$H/$RUN
[ "$(x "[ -e $R/stop ] && echo stop; pgrep -c -f -- '--run-name $RUN( |\$)' || true" | paste -sd' ')" = "stop 0" ] \
  || fail "no stop file, or a trainer of $RUN runs"
log "stop file and no trainer: $(x "tail -n 1 $R/logs/stop_at.log")"
timeout 1800 /home/jupyter/rnd/.venv/bin/python3 "$HERE/s3_box_copy.py" copy "$RUN" "$BOX" "$PORT" --stops "$K" \
  --keep-optimizer "$KEEP" --folder checkpoints --box-h "$H" --card cf-513 --record "$CF/$RUN/s3_box_record.tsv" \
  || fail "S3 copy failed"
timeout 1800 python3 "$HERE/s3_pair_check.py" "$RUN" "$K" "$CODE" "$STEM" || fail "the ${K}k pair does not load from S3"
BOX=$BOX BOX_PORT=$PORT RUN=$RUN STOP_K=100 CF=$CF bash "$HERE/set_stop_k.sh" || fail "set_stop_k.sh 100 failed"
x "cd $R && rm -f stop && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null" || fail "no start"
log "stop file removed, supervise.sh started"
end=$(( $(date +%s) + 600 ))
until x "grep -q 'resumed .*_${K}k.pth at step ${K}000' $R/logs/train.log" || [ "$(date +%s)" -ge "$end" ]; do sleep 15; done
x "tail -n 2 $R/logs/supervise.log; grep -E 'run.sh: |resumed ' $R/logs/train.log | tail -n 2 | cut -c1-220"
