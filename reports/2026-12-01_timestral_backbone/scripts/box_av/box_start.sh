#!/bin/bash
# cf#513, 2026-12-23: the launcher of one trainer on a box of one GPU run by the runner of cf-513av (bb_start.sh for any box): wait for the
# end of setup_<x>.sh, then logs/GO_<run>, start_<x>.sh <run> 0 with SKIP_READY=1 (the Hub stream), then at its event TRAINER START the
# watch of the stop rule (watch_<x>.sh) and the end copy (end_copy_<x>.sh).
#   setsid -f nohup bash box_start.sh <x> <run> "<GO text>" >> logs/box_start_<x>.log 2>&1 < /dev/null
X=${1:?}; RUN=${2:?}; GO=${3:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
until grep -q "setup_$X: end" "$L/setup_$X.log" 2> /dev/null; do
  grep -q "setup_$X: FAIL" "$L/setup_$X.log" 2> /dev/null && { echo "$(date -u +%FT%TZ) ROW START HOLD $RUN on cf-513$X: setup_$X.sh failed" >> "$L/events.log"; exit 2; }
  sleep 20
done
echo "$(date -u +%FT%TZ) GO: $GO" > "$L/GO_$RUN"
SKIP_READY=1 bash "$W/start_$X.sh" "$RUN" 0 >> "$L/start_$RUN.log" 2>&1 &
st=$!
until grep -q "TRAINER START $RUN " "$L/events.log" 2> /dev/null; do kill -0 $st 2> /dev/null || { echo "$(date -u +%FT%TZ) box_start $X: start_$X.sh ended before TRAINER START"; exit 2; }; sleep 30; done
cd "$W" && RUNS="$RUN" setsid -f nohup bash "watch_$X.sh" >> "$L/watch_$X.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_$X.sh" "$RUN" >> "$L/end_copy_$RUN.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) box_start $X: watch_$X.sh and end_copy_$X.sh started"
wait $st
echo "$(date -u +%FT%TZ) box_start $X: end"
