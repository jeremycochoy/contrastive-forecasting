#!/bin/bash
# v2 (2026-12-04 10:35 UTC, the link rule of the orchestrator): also LINK LOW, a box download below 40 MB/s with a
# mean GPU use below 60 % and a live trainer, at each poll for 30 min or more (the run then moves to a new box).
# The waiter of the runner for timestral_w4096_tau03_sigrege01 (cf#513) on cf-513e. Each POLL s it reads the box
# over ssh and the elisa puller log. It prints one line for each new fact, and it ends (so the runner wakes up) at:
#   - SCORES <k>k: the 2 B4 scores (full context and --context 1024) of a stop are done;
#   - an anomaly: no ssh for 3 polls, a new start of the trainer, an EMERGENCY save, a new FAILED line of the heads or
#     the scores, a new Traceback in train.log, no trainer and no stop file, no puller poll for 25 min;
#   - STOP FILE: the run ended (stop_at.sh wrote the stop file);
#   - HEARTBEAT: MAX_MIN minutes with no other end (the status of the run).
# The state file keeps the facts that were reported, so a new waiter reports only new facts.
#   RUN=<run> [BOX=root@<ip> PORT=<port>] bash wait_run.sh   (as a background task of the runner; wait_sigrege01_v2.sh with the run name in RUN)
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513
RUN="${RUN:?}"
BOX="${BOX:-root@195.139.71.84}"; PORT="${PORT:-50716}"   # cf-513f from 2026-12-06 14:38 UTC (cf-513e: root@76.100.228.184 -p 25099)
STATE=$CF/runner/wait_$RUN.state
PULL_LOG=$CF/logs/pull_$RUN.log
POLL="${POLL:-120}"; MAX_MIN="${MAX_MIN:-60}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
touch "$STATE"
get() { grep -m1 "^$1 " "$STATE" | cut -d' ' -f2-; }
put() { { grep -v "^$1 " "$STATE"; echo "$1 $2"; } > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"; }
end=$(( $(date +%s) + MAX_MIN * 60 )); fails=0
while :; do
  q=$(timeout 90 ssh -n -p "$PORT" $O "$BOX" "bash /workspace/cf513/query_run.sh $RUN" 2>/dev/null)
  if [ -z "$q" ]; then
    fails=$((fails + 1))
    [ "$fails" -ge 3 ] && { echo "$(date -u +%FT%TZ) ANOMALY: no ssh answer from cf-513e for $fails polls"; exit 0; }
    sleep "$POLL"; continue
  fi
  fails=0
  val() { sed -n "s/^$1 //p" <<< "$q"; }
  read -r step loss sps <<< "$(val train)"
  read -r rxb rxt <<< "$(val rx)"; gm=$(val gpumean); rate=""
  last=$(get rxlast)
  if [ -n "$last" ] && [[ "$rxb" =~ ^[0-9]+$ ]]; then
    read -r lb lt <<< "$last"
    [ $((rxt - lt)) -gt 0 ] && [ $((rxt - lt)) -lt 1200 ] && rate=$(python3 -c "print('%.1f' % (($rxb - $lb) / ($rxt - $lt) / 1e6))")
  fi
  [[ "$rxb" =~ ^[0-9]+$ ]] && put rxlast "$rxb $rxt"
  status="step $step, loss $loss, $sps steps/s, box download ${rate:-?} MB/s, mean GPU use ${gm:-?} %, trainer alive $(val alive), saves [$(val saves)], heads [$(val heads)], scores [$(val scores)], head log [$(val headstep)], gpu MiB,% $(val gpu), S3 objects $(wc -l < $CF/$RUN/s3_box_record.tsv 2>/dev/null || echo 0)"
  now=$(date -u +%FT%TZ)
  # anomalies
  for key in starts emergency failed tb; do
    v=$(val $key); old=$(get $key); old=${old:-$([ $key = starts ] && echo 1 || echo 0)}
    if [ -n "$v" ] && [ "$v" -gt "$old" ]; then put $key "$v"; echo "$now ANOMALY: $key $old -> $v; $status"; exit 0; fi
  done
  if [ "$(val stop)" = 1 ]; then
    [ "$(get stopfile)" = 1 ] || { put stopfile 1; echo "$now STOP FILE: the run ended; $status"; exit 0; }
  elif [ "$(val alive)" = 0 ]; then
    # supervise.sh sleeps 60 s between 2 starts: report only a second poll with no trainer
    if [ "$(get noalive)" = 1 ]; then put noalive 0; echo "$now ANOMALY: no trainer and no stop file for 2 polls; $status"; exit 0; fi
    put noalive 1
  else
    put noalive 0
  fi
  last_poll=$(grep 'poll:' "$PULL_LOG" | tail -n 1 | cut -c1-20)
  if [ -n "$last_poll" ] && [ $(( $(date +%s) - $(date -d "$last_poll" +%s) )) -gt 1500 ]; then
    [ "$(get pullwarn)" = "$last_poll" ] || { put pullwarn "$last_poll"; echo "$now ANOMALY: the last puller poll is $last_poll; $status"; exit 0; }
  fi
  # the link rule: a download below 40 MB/s, a mean GPU use below 60 % and a live trainer, for 30 min or more
  if [ -n "$rate" ] && [[ "$gm" =~ ^[0-9]+$ ]] && [ "$(val alive)" = 1 ] \
      && python3 -c "import sys; sys.exit(0 if $rate < 40 and $gm < 60 else 1)"; then
    since=$(get starved_since); [ -n "$since" ] && [ "$since" != 0 ] || { since=$(date +%s); put starved_since "$since"; }
    if [ $(( $(date +%s) - since )) -ge 1800 ]; then
      put starved_since 0; echo "$now LINK LOW for $(( ($(date +%s) - since) / 60 )) min; $status"; exit 0
    fi
  else
    put starved_since 0
  fi
  # the scores of a stop
  for k in 10 25 50 75 100 125 150 166; do
    s=" $(val scores) "
    if [[ "$s" == *" $k:b4 "* && "$s" == *" $k:b4_c1024 "* ]] && ! grep -q -x "done $k" "$STATE"; then
      echo "done $k" >> "$STATE"; echo "$now SCORES ${k}k: $status"; exit 0
    fi
  done
  [ "$(date +%s)" -lt "$end" ] || { echo "$now HEARTBEAT: $status"; exit 0; }
  sleep "$POLL"
done
