#!/bin/bash
# The head dispatcher of the 2 second stages of cf#513 (run_head_boxes_brief.md, option B of the orchestrator,
# 2026-12-14): each local-copy head box, when its setup is READY and its last stop is complete, takes the oldest waiting
# stop of QUEUE whose pair is in S3: head_box_start.sh <K> (the pair from S3 with md5 = ETag, the head, the 2 scores),
# then pull_head_box.sh <K> (the head final to S3, the 2 scores to elisa). One head at a time on each box.
# BOXES: lines "<label> <ssh target> <port>" (head_boxes/boxes.txt; a line added later joins at the next poll).
# QUEUE: lines "<run> <K>" in the order of their saves (head_boxes/queue.txt).
# It prints one line for each event: START, COMPLETE, IDLE (a READY box with no stop to start), FAILED, a box with a
# FAIL in its setup. The file head_boxes/dispatch_stop ends it.
# v2 (the order of the orchestrator of 2026-12-14 about 22:51 UTC): each new head and its 2 scores use the code snapshot
# NEW_CODE (code_04a7ce72, the head speed code). Before a start, the box must hold it with the md5 of elisa
# (head_boxes/logs/code_<sha8>_<label>.log has MATCH); then HEAD_CODE in run.env and SCORE_CODE in score.env of the run
# on the box name it, and pull_head_box.sh gets its sha8. A box with no checked copy takes no stop. The state files of
# v1 (head_boxes/dispatch/) stay.
#   setsid -f nohup bash head_dispatch_v2.sh >> head_boxes/logs/dispatch.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; HB=$CF/head_boxes; ST=$HB/dispatch; POLL="${POLL:-60}"
BOXES=$HB/boxes.txt; QUEUE=$HB/queue.txt
NEW_CODE="${NEW_CODE:-/workspace/cf513/code_04a7ce72}"; NEW_SHA=$(basename "$NEW_CODE"); NEW_SHA=${NEW_SHA#code_}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$ST"
log() { echo "$(date -u +%FT%TZ) dispatch: $*"; }
logdir() { case "$1" in timestral_w8192_align_rep1c_cov_d2z80k) echo "$CF/stage2_box/logs" ;; *) echo "$CF/stage2_rep0/logs" ;; esac; }
in_s3() { grep -q -E "/${1}_${2}k_optimizer\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null; }
log "start (v2, new heads on $NEW_CODE): boxes $(cut -d' ' -f1 "$BOXES" | paste -sd' '), queue $(awk '{print $1":"$2}' "$QUEUE" | sed 's/timestral_w8192_align_//' | paste -sd' ')"
while [ ! -e "$HB/dispatch_stop" ]; do
  while read -r label box port; do
    [ -n "${label:-}" ] || continue
    [ -e "$ST/$label.broken" ] && continue
    setup=$HB/logs/setup_local_$label.log
    if grep -q ": FAIL" "$setup" 2> /dev/null; then
      log "FAILED $label: its setup: $(grep ': FAIL' "$setup" | tail -n 1 | cut -c1-160)"; touch "$ST/$label.broken"; continue
    fi
    grep -q "READY" "$setup" 2> /dev/null || continue
    if [ -s "$ST/$label.current" ]; then
      read -r run k < "$ST/$label.current"
      grep -q 'end: the stop is complete' "$(logdir "$run")/pull_${k}k_${label}.log" 2> /dev/null || continue
      log "COMPLETE $label $run ${k}k"
      echo "$run $k $label" >> "$ST/done.txt"; : > "$ST/$label.current"
    fi
    item=""
    while read -r run k; do
      [ -n "${run:-}" ] || continue
      grep -q -x "$run $k" "$ST/assigned.txt" 2> /dev/null && continue
      in_s3 "$run" "$k" && { item="$run $k"; break; }
    done < "$QUEUE"
    if [ -z "$item" ]; then
      [ -e "$ST/$label.idle" ] || { log "IDLE $label: no waiting stop with its pair in S3"; touch "$ST/$label.idle"; }
      continue
    fi
    grep -q "MATCH" "$HB/logs/code_${NEW_SHA}_$label.log" 2> /dev/null && ! grep -q "MISMATCH" "$HB/logs/code_${NEW_SHA}_$label.log" \
      || { [ -e "$ST/$label.nocode" ] || { log "WAIT $label: no checked copy of $NEW_CODE on the box yet"; touch "$ST/$label.nocode"; }; continue; }
    rm -f "$ST/$label.idle" "$ST/$label.nocode"
    read -r run k <<< "$item"
    set_code=$(timeout 120 ssh -n $O -p "$port" "$box" "cd /workspace/cf513/$run && { grep -q '^HEAD_CODE=' run.env && sed -i 's#^HEAD_CODE=.*#HEAD_CODE=$NEW_CODE#' run.env || echo 'HEAD_CODE=$NEW_CODE' >> run.env; } && sed -i 's#^SCORE_CODE=.*#SCORE_CODE=$NEW_CODE#' score.env && grep -h -E '^(HEAD_CODE|SCORE_CODE)=' run.env score.env | paste -sd' '" 2>&1 < /dev/null)
    [ "$set_code" = "HEAD_CODE=$NEW_CODE SCORE_CODE=$NEW_CODE" ] || { log "FAILED $label: the code switch of $run: $set_code"; touch "$ST/$label.broken"; continue; }
    echo "$run $k" >> "$ST/assigned.txt"
    out=$(BOX=$box PORT=$port RUN=$run LABEL=$label bash "$CF/runner/head_box_start.sh" "$k" 2>&1 < /dev/null)
    echo "$out" > "$ST/${label}_${run}_${k}k_start.log"
    if ! grep -q "the head of ${k}k and its score loop started" <<< "$out"; then
      log "FAILED $label $run ${k}k: head_box_start.sh: $(grep -E 'ABORT|FAIL' <<< "$out" | tail -n 1 | cut -c1-200)"
      sed -i "\#^$run $k\$#d" "$ST/assigned.txt"; touch "$ST/$label.broken"; continue
    fi
    BOX=$box PORT=$port RUN=$run LABEL=$label SHA=$NEW_SHA setsid -f nohup bash "$CF/runner/pull_head_box.sh" "$k" \
      >> "$(logdir "$run")/pull_${k}k_${label}.log" 2>&1 < /dev/null
    echo "$run $k" > "$ST/$label.current"
    log "START $label $run ${k}k: head and score code $NEW_SHA ($set_code)"
  done < "$BOXES"
  sleep "$POLL"
done
log "dispatch_stop: end"
