#!/bin/bash
# cf#513, 2026-12-22 (cf-513av, rows 6 and 10): after the start of a row (the event TRAINER START of the row in logs/events.log), the
# watch of the stop rule (watch_av.sh with RUNS=<row>, log logs/watch_av_<row suffix>.log) and the end copy (end_copy_av.sh <row>).
#   setsid -f nohup bash ab_follow_av.sh <row run> >> logs/ab_follow.log 2>&1 < /dev/null
ROW=${1:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
until grep -q "TRAINER START $ROW " "$L/events.log" 2> /dev/null; do grep -q -E "ROW START HOLD ${ROW##*_ab}|TRAINER START ABORT $ROW" "$L/events.log" 2> /dev/null && exit 2; sleep 60; done
cd "$W" && RUNS="$ROW" setsid -f nohup bash watch_av.sh >> "$L/watch_av_ab${ROW##*_ab}.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_av.sh" "$ROW" >> "$L/end_copy_$ROW.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) ab_follow: watch_av.sh and end_copy_av.sh started for $ROW"
