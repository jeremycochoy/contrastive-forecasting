#!/bin/bash
# The waiter of the runner for a run of cf#513 with pause_loop.sh (the run at window 8,192 on cf-513q: the trainer stops
# at each stop save for the head and the 2 scores). It is wait_box.sh with these changes: a new start of the trainer
# after a stop is no anomaly, the stop file of a stop is no end, the speed window starts again after each pause, and
# the last line of pause_loop.log gives 2 more ends: ANOMALY at a FAILED line, END at 'end: all stops'. Each POLL s it reads the box over ssh
# (query_resume.sh), the elisa puller log and the new rows of the resumed losses CSV on elisa. It prints one line for
# each new fact, and it ends (so the runner wakes up) at:
#   - SCORES <k>k: the 2 B4 scores (full context and --context 1024) of a stop are done;
#   - an anomaly: no ssh for 3 polls, a new start of the trainer, an EMERGENCY save, a new FAILED line of the heads or
#     the scores, a new Traceback in train.log, no trainer and no stop file for 2 polls, no puller poll for 25 min;
#   - ALARM SLOW: over a window of 20 min or more, the rate of the trainer is below SLOW_FREE steps/s with no head and
#     no score on the box, or below SLOW_BUSY steps/s with one (the first part of the run on cf-513k: 2.05 steps/s
#     with no head, about 1.05 with a head, about 1.4 with a score);
#   - ALARM GPU MEMORY: the GPU memory in use is above GPU_MAX MiB (the box has 32,607 MiB);
#   - ALARM NOT FINITE: a value that is not finite in a new row of the resumed losses CSV;
#   - STOP FILE: the run ended (stop_at.sh wrote the stop file);
#   - HEARTBEAT: MAX_MIN minutes with no other end (the status of the run).
# The state file keeps the facts that were reported, so a new waiter reports only new facts.
#   RUN=<run> BOX=root@<ip> PORT=<port> [STOP_LIST="10 25 ..."] bash wait_pause.sh
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513
RUN="${RUN:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"
STATE="${STATE:-$CF/runner/wait_pause_$RUN.state}"
PULL_LOG="${PULL_LOG:-$CF/logs/pull_$RUN.log}"; RECORD="${RECORD:-$CF/$RUN/s3_box_record.tsv}"   # for a second box of the run
CSV="${CSV:-$CF/$RUN/checkpoints/${RUN}_losses.csv}"
STOP_LIST="${STOP_LIST:-10 25 50 75 100 125 150 166}"
POLL="${POLL:-120}"; MAX_MIN="${MAX_MIN:-60}"
SLOW_FREE="${SLOW_FREE:-1.6}"; SLOW_BUSY="${SLOW_BUSY:-0.8}"; GPU_MAX="${GPU_MAX:-31000}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
touch "$STATE"
get() { grep -m1 "^$1 " "$STATE" | cut -d' ' -f2-; }
put() { { grep -v "^$1 " "$STATE"; echo "$1 $2"; } > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"; }
end=$(( $(date +%s) + MAX_MIN * 60 )); fails=0
while :; do
  BOX=$BOX PORT=$PORT bash "$CF/runner/key_heal.sh" > /dev/null 2>&1 || true   # vast.ai can drop the key of elisa
  q=$(timeout 90 ssh -n -p "$PORT" $O "$BOX" "bash /workspace/cf513/query_pause.sh $RUN" 2>/dev/null)
  if [ -z "$q" ]; then
    fails=$((fails + 1))
    [ "$fails" -ge 3 ] && { echo "$(date -u +%FT%TZ) ANOMALY: no ssh answer from $BOX -p $PORT for $fails polls"; exit 0; }
    sleep "$POLL"; continue
  fi
  fails=0
  val() { sed -n "s/^$1 //p" <<< "$q"; }
  read -r step loss sps <<< "$(val train)"
  read -r nheads nscores <<< "$(val busy)"
  read -r rxb rxt <<< "$(val rx)"; gm=$(val gpumean); rate=""
  last=$(get rxlast)
  if [ -n "$last" ] && [[ "$rxb" =~ ^[0-9]+$ ]]; then
    read -r lb lt <<< "$last"
    [ $((rxt - lt)) -gt 0 ] && [ $((rxt - lt)) -lt 1200 ] && rate=$(python3 -c "print('%.1f' % (($rxb - $lb) / ($rxt - $lt) / 1e6))")
  fi
  [[ "$rxb" =~ ^[0-9]+$ ]] && put rxlast "$rxb $rxt"
  gpu=$(val gpu); mem=${gpu%%,*}
  status="pause [$(val pause | cut -c22-120)], step $step, loss $loss, $sps steps/s, heads ${nheads:-?} scores ${nscores:-?} running, box download ${rate:-?} MB/s, mean GPU use ${gm:-?} %, trainer alive $(val alive), saves [$(val saves)], heads [$(val heads)], scores [$(val scores)], head log [$(val headstep)], gpu MiB,% $gpu of $(val gputotal), S3 objects $(wc -l < $RECORD 2>/dev/null || echo 0)"
  now=$(date -u +%FT%TZ)
  for key in emergency failed tb; do
    v=$(val $key); old=$(get $key); old=${old:-$([ $key = starts ] && echo 1 || echo 0)}
    if [ -n "$v" ] && [ "$v" -gt "$old" ]; then put $key "$v"; echo "$now ANOMALY: $key $old -> $v; $status"; exit 0; fi
  done
  pl=$(val pause)
  if [[ "$pl" == *FAILED* ]] && [ "$(get pausefail)" != "$pl" ]; then put pausefail "$pl"; echo "$now ANOMALY: $pl; $status"; exit 0; fi
  if [[ "$pl" == *"end: all stops"* ]]; then echo "$now END: $pl; $status"; exit 0; fi
  if [ "$(val stop)" = 1 ]; then
    put noalive 0
  elif [ "$(val alive)" = 0 ]; then
    if [ "$(get noalive)" = 1 ]; then put noalive 0; echo "$now ANOMALY: no trainer and no stop file for 2 polls; $status"; exit 0; fi
    put noalive 1
  else
    put noalive 0
  fi
  last_poll=$(grep 'poll:' "$PULL_LOG" | tail -n 1 | cut -c1-20)
  if [ -n "$last_poll" ] && [ $(( $(date +%s) - $(date -d "$last_poll" +%s) )) -gt 1500 ]; then
    [ "$(get pullwarn)" = "$last_poll" ] || { put pullwarn "$last_poll"; echo "$now ANOMALY: the last puller poll is $last_poll; $status"; exit 0; }
  fi
  # ALARM GPU MEMORY (once for each level of 1,000 MiB above GPU_MAX)
  if [[ "$mem" =~ ^[0-9]+$ ]] && [ "$mem" -gt "$GPU_MAX" ] && [ "$(get gpualarm)" != "$((mem / 1000))" ]; then
    put gpualarm "$((mem / 1000))"; echo "$now ALARM GPU MEMORY: $mem MiB in use (limit $GPU_MAX); $status"; exit 0
  fi
  # ALARM SLOW: the rate over the window since the mark (20 min or more), with no new start of the trainer between
  [ "$(val alive)" = 1 ] || put mark ""   # no speed window across a pause
  if [[ "$step" =~ ^[0-9]+$ ]] && [ "$step" -gt 0 ] && [ "$(val alive)" = 1 ]; then
    busy=$(( ${nheads:-0} + ${nscores:-0} ))
    read -r mstep mtime mbusy <<< "$(get mark)"
    if [ -z "${mstep:-}" ] || [ "$step" -lt "$mstep" ]; then
      put mark "$step $(date +%s) $busy"
    elif [ $(( $(date +%s) - mtime )) -ge 1200 ]; then
      w=$(( $(date +%s) - mtime )); busy=$(( busy + mbusy ))
      r=$(python3 -c "print('%.2f' % (($step - $mstep) / $w))")
      lim=$([ "$busy" -gt 0 ] && echo "$SLOW_BUSY" || echo "$SLOW_FREE")
      put mark "$step $(date +%s) $(( ${nheads:-0} + ${nscores:-0} ))"
      if python3 -c "import sys; sys.exit(0 if $r < $lim else 1)"; then
        echo "$now ALARM SLOW: $r steps/s from step $mstep to $step over $((w / 60)) min (limit $lim, a head or a score on the box: $([ "$busy" -gt 0 ] && echo yes || echo no)); $status"; exit 0
      fi
    fi
  fi
  # ALARM NOT FINITE: the new rows of the resumed losses CSV on elisa (the puller copies it each 10 min)
  if [ -s "$CSV" ]; then
    [ "$(get csvname)" = "$(basename "$CSV")" ] || { put csvname "$(basename "$CSV")"; put csvoff 0; }   # a new file: from its start
    off=$(get csvoff); off=${off:-0}
    out=$(python3 - "$CSV" "$off" <<'PY'
import math, sys
path, off = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as f:
    head = f.readline().decode().strip().split(",")
    start = max(off, f.tell())
    f.seek(start)
    data = f.read()
cut = data.rfind(b"\n") + 1          # only whole lines
bad, n = [], 0
for line in data[:cut].decode().splitlines():
    vals = line.split(",")
    if len(vals) != len(head):
        continue
    n += 1
    for k, v in zip(head, vals):
        try:
            if not math.isfinite(float(v)):
                bad.append("step %s %s=%s" % (vals[0], k, v))
        except ValueError:
            pass
print(start + cut, n, "; ".join(bad[:5]) or "-")
PY
)
    read -r noff nrows badtxt <<< "$out"
    [[ "$noff" =~ ^[0-9]+$ ]] && put csvoff "$noff"
    if [ -n "${badtxt:-}" ] && [ "$badtxt" != "-" ]; then
      echo "$now ALARM NOT FINITE in $CSV: $badtxt; $status"; exit 0
    fi
  fi
  for k in ${WAKE_SAVES:-}; do   # SAVE <k>k: the pair of a stop is on the box (its head trains on a head box)
    if [[ " $(val saves) " == *" $k "* ]] && ! grep -q -x "saved $k" "$STATE"; then
      echo "saved $k" >> "$STATE"; echo "$now SAVE ${k}k: $status"; exit 0
    fi
  done
  for k in $STOP_LIST; do
    s=" $(val scores) "
    if [[ "$s" == *" $k:b4 "* && "$s" == *" $k:b4_c1024 "* ]] && ! grep -q -x "done $k" "$STATE"; then
      echo "done $k" >> "$STATE"; echo "$now SCORES ${k}k: $status"; exit 0
    fi
  done
  [ "$(date +%s)" -lt "$end" ] || { echo "$now HEARTBEAT: $status"; exit 0; }
  sleep "$POLL"
done
