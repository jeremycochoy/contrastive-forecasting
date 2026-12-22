#!/bin/bash
# cf#513, 2026-12-16: the elisa puller of one head stop (pull_head_v3.sh of scratch_b256 with EVENTS from the environment,
# for run_w32k_ramp_brief.md; the first lines below are those of pull_head_v3.sh):
#   - S3 gets the head final AND its optimizer file (the brief: "Each head final and its optimizer file in S3, md5 =
#     ETag"); copy_file never writes to a key that holds an object, and checks the ETag against the box file;
#   - LABELS=" " (a space): no score on this box; the puller ends when S3 holds the 2 head files.
# Each SLEEP s it pulls the head log, the head finals, the head losses CSV and <k>k.done, results/, the eval folders to
# $CF/<run>/, and the box logs to logs_box_<label>_<k>k/.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> SHA=3c5e53e4 [LABELS="b4 b4_c8192 b4_c1024"] \
#     setsid -f nohup bash pull_head_v3.sh <k> >> <log> 2>&1 < /dev/null
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; SLEEP="${SLEEP:-180}"; SHA="${SHA:?}"
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; H=/workspace/cf513; L=$CF/$RUN; PY=/home/jupyter/rnd/.venv/bin/python3
LABELS="${LABELS:-b4 b4_c8192 b4_c1024}"; NL=$(wc -w <<< "$LABELS"); EVENTS="${EVENTS:?}"
XS="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p "$L/logs_box_${LABEL}_${K}k" "$L/heads" "$L/results_box" "$L/eval"
log "start: the ${K}k stop of $RUN from $LABEL, a poll each $SLEEP s, score labels '$LABELS'"
while :; do
  BOX=$BOX PORT=$PORT bash "$CF/runner/key_heal.sh" > /dev/null 2>&1 || true
  timeout 600 rsync -a --include="head_${K}k.log" --include="head${K}_*" --exclude='head_*.log' --exclude='head[0-9]*' -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box_${LABEL}_${K}k/" < /dev/null || log "pull of logs failed"
  timeout 900 rsync -a --include='*/' --include="*_${K}k_resblock*_final.pth" --include="*_${K}k_resblock*.csv" --include="${K}k.done" --exclude='*' \
    -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed"
  timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null 2> /dev/null || true
  timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
    -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null 2> /dev/null || true
  timeout 1200 "$PY" - "$T" "$RUN" "$BOX" "$PORT" "$H" "$L/s3_box_record.tsv" "$K" <<'PYTHON'
import re
import sys
import time
T, run, target, port, h, record, k = sys.argv[1:]
sys.path.insert(0, T)
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {run}: {message}", flush=True)


folder = f"{h}/{run}/heads/checkpoints"
done = S.recorded(record)
want = re.compile(re.escape(run) + r"(?:_r\d+)?_" + k + r"k_resblock(?:_r\d+)?_final(?:_optimizer)?\.pth")
names = sorted(n for n in box.run(f"ls {folder}").stdout.split() if want.fullmatch(n))
for name in names:
    key = f"manual/cf_runs/cf-513/{run}/heads/{name}"
    if key not in done and S.copy_file(box, client, key, f"{folder}/{name}", log):
        with open(record, "a") as f:
            f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")
        done.add(key)
both = any(n.endswith("_final.pth") for n in names) and any(n.endswith("_final_optimizer.pth") for n in names)
sys.exit(0 if both and all(f"manual/cf_runs/cf-513/{run}/heads/{n}" in done for n in names) else 3)
PYTHON
  s3=$?; n=0
  for c in $LABELS; do   # a score counts when elisa has its summary and its results file with 97 rows (and the header)
    f=$L/eval/${K}k/${c}_$SHA/gift_eval_results; m=$L/logs_box_${LABEL}_${K}k/rows_${c}.txt
    [ -s "$f/summary.txt" ] || continue
    if [ ! -s "$m" ]; then   # once: the lines of the results file on the box, then the final pull of the score folder
      rows=$(timeout 60 $XS -n "$BOX" "wc -l < $H/$RUN/eval/${K}k/${c}_$SHA/gift_eval_results/all_results.csv" 2> /dev/null)
      [ "$rows" = 98 ] && timeout 600 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
        -e "$XS" "$BOX:$H/$RUN/eval/${K}k/${c}_$SHA/" "$L/eval/${K}k/${c}_$SHA/" < /dev/null \
        && echo "$(date -u +%FT%TZ) ${K}k $c: the results file on $LABEL has 98 lines (97 rows and the header) before the final pull; on elisa after it: $(wc -l < "$f/all_results.csv") lines" > "$m"
      [ -s "$m" ] && log "$(cat "$m")" || log "${K}k $c: the results file on $LABEL has ${rows:-no} lines, not 98: next poll"
    fi
    [ -s "$m" ] && [ "$(wc -l < "$f/all_results.csv" 2> /dev/null || echo 0)" = 98 ] && n=$((n + 1))
  done
  log "poll: head final and its optimizer file in S3: $([ "$s3" = 0 ] && echo yes || echo no), scores of ${K}k on elisa: $n of $NL, $(grep -h -E '^\[ *[0-9]+\]' "$L/logs_box_${LABEL}_${K}k/head_${K}k.log" 2> /dev/null | tail -n 1 | cut -c1-80)"
  if [ "$s3" = 0 ] && [ "$n" = "$NL" ]; then   # an event line for the runner (logs/events.log of scratch_b256)
    if [ "$NL" -gt 0 ]; then
      line=""; for c in $LABELS; do line="$line $c $(grep -E '^GM-(MASE|CRPS)' "$L/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt" | awk '{print $NF}' | paste -sd/)"; done
      echo "$(date -u +%FT%TZ) STOP COMPLETE $RUN ${K}k (GM-MASE/GM-CRPS):$line" >> "$EVENTS"
    else
      echo "$(date -u +%FT%TZ) HEAD IN S3 $RUN ${K}k: the head final and its optimizer file (from $LABEL)" >> "$EVENTS"
    fi
    log "end: the stop is complete"; exit 0
  fi
  sleep "$SLEEP"
done
