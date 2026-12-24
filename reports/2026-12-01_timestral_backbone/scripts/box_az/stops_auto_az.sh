#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md, cf-513az): the records of each complete stop of this box, one after the other. For each
# new line "STOP COMPLETE <run> <k>k" of logs/events.log (pull_head_v4.sh: the head final and its optimizer file in S3, the 3 scores
# on elisa): stop_commit_az.sh <row or extra id> <k> f2c21236 (stop_<k>k.md against the reference at the same step, scores.csv, the
# eval folders, the head losses, the logs, then the commit and the push in wt_box_az). Then the event STOP RECORDED with the scores
# and the commit. The recorded stops: logs/stops_recorded.txt ("<run> <k>"). A failed stop_commit_az.sh runs again at the next pass
# (scores.csv replaces the rows of the same run and step). The file STOP_STOPS_AUTO ends it.
#   setsid -f nohup bash stops_auto_az.sh >> logs/stops_auto_az.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_az; L=$W/logs; D=$L/stops_recorded.txt; touch "$D"
source "$W/lib_az.sh"
log() { echo "$(date -u +%FT%TZ) stops_auto: $*"; }
log "start"
while [ ! -e "$W/STOP_STOPS_AUTO" ]; do
  grep -o -E "STOP COMPLETE [^ ]+ [0-9]+k" "$L/events.log" | awk '{print $3, $4}' | awk '!s[$0]++' > /tmp/stops_auto_az.txt
  while read -r run kk; do
    k=${kk%k}; grep -q -x -F "$run $k" "$D" && continue
    row=$(row_of "$run") || { log "no row for $run: skip"; echo "$run $k" >> "$D"; continue; }
    log "row $row ${k}k: stop_commit_az.sh"
    out=$(timeout 900 bash "$W/stop_commit_az.sh" "$row" "$k" f2c21236 2>&1); rc=$?
    echo "$out" | tail -n 4 | sed 's/^/  /'
    if [ "$rc" = 0 ]; then
      echo "$run $k" >> "$D"
      c=$(grep -m 1 -o -E '^[0-9a-f]{8} ' <<< "$out"); s=$(grep -m 1 '^SCORES ' <<< "$out")
      echo "$(date -u +%FT%TZ) STOP RECORDED row $row ${k}k (32,768, 8,192, 1,024): ${s##*: }; commit ${c% }" >> "$L/events.log"
    else
      log "row $row ${k}k: stop_commit_az.sh rc $rc: again at the next pass"
    fi
  done < /tmp/stops_auto_az.txt
  sleep 60
done
log "end: stop file"
