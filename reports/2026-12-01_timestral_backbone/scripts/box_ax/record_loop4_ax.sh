#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md, "Records and messages"): the records of each stop that cf-513ax scores, one after the other
# (one git worktree). Each 60 s it reads logs/events.log; for each line "STOP COMPLETE <run> <k>k" that logs/recorded.txt does not hold,
# it runs stop_commit_ax.sh <row or id> <k> f2c21236 (stop_<k>k.md against the reference, scores.csv, eval, logs; commit; rebase; lint;
# push) and writes the event "RECORDED <id> <k>k: <commit>: <3 scores>" or "RECORD FAILED <id> <k>k". A stop of a low-priority run
# (SC64, SC128b: the owner cf-513aw compares them with other references) gets the event "RECORD MANUAL" (the runner writes it). The
# runner sends the lines to the orchestrator and to the owner of the run, and the PR comment. The file STOP_RECORD_LOOP ends it.
# v4 (02:0x UTC): only SC64 and SC128b go to record_sc_ax.sh; the other low runs (L9, the 9+9 run) and row C0 go to stop_commit_ax.sh.
# v3 (01:2x UTC 2026-12-23): a stop of SC64 or SC128b goes to record_sc_ax.sh (the stop table of the owner cf-513aw).
# v2 (23:5x UTC): the score code of each run is SCORE_CODE of its elisa score.env (box_train/<run>/score.env; row 10: df669ea0), else
# f2c21236.
#   setsid -f nohup bash record_loop4_ax.sh >> logs/record_loop_ax.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ax; L=$W/logs; SHA=f2c21236
source "$W/lib_ax.sh"
log() { echo "$(date -u +%FT%TZ) record_loop: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
touch "$L/recorded.txt"
log "start (v4: the score code of each run, SC64 and SC128b by record_sc_ax.sh)"
while [ ! -e "$W/STOP_RECORD_LOOP" ]; do
  while read -r run k; do
    key="$run $k"
    grep -q -x -F "$key" "$L/recorded.txt" && continue
    id=$(row_of "$run") || { log "no row or id for $run"; echo "$key" >> "$L/recorded.txt"; continue; }
    sha=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"' _ "$CF/box_train/$run/score.env" 2> /dev/null); sha=${sha##*/code_}; sha=${sha:0:8}
    if [ "$id" = SC64 ] || [ "$id" = SC128b ]; then   # v3: a small blue model: the stop table of its owner cf-513aw (v4: only these 2)
      out=$(timeout 900 bash "$W/record_sc_ax.sh" "$(tr 'A-Z' 'a-z' <<< "$id")" "${k%k}" "${sha:-$SHA}" 2>&1); rc=$?
    else
      out=$(timeout 900 bash "$W/stop_commit_ax.sh" "$id" "${k%k}" "${sha:-$SHA}" 2>&1); rc=$?
    fi
    echo "$out" > "$L/stop_commit_${id}_${k}.log"
    if [ "$rc" = 0 ] && grep -q "^SCORES " <<< "$out"; then
      commit=$(grep -E '^[0-9a-f]{8} ' <<< "$out" | tail -n 1 | cut -c1-8)
      ev "RECORDED $id ${k}: commit ${commit:-?}: $(grep '^SCORES ' <<< "$out" | sed 's/^SCORES [^:]*: //')"
    else
      ev "RECORD FAILED $id ${k}: exit code $rc ($(tail -n 2 <<< "$out" | paste -sd'|' | cut -c1-200))"
    fi
    echo "$key" >> "$L/recorded.txt"
  done < <(sed -nE 's/^[^ ]+ STOP COMPLETE ([^ ]+) ([0-9]+k) .*/\1 \2/p' "$L/events.log")
  sleep 60
done
log "end (STOP_RECORD_LOOP)"
