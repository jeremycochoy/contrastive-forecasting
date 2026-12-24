#!/bin/bash
# The elisa puller of a head box of cf#513 (head_box_start.sh). Each SLEEP s it pulls the head finals, the head losses
# CSV and <k>k.done, results/, the eval folders to $CF/<run>/ (the places of pull_box.sh), and the box logs to
# logs_box_<label>_<k>k/. It copies each head final to S3 (copy_file: never to a key that holds an object) and writes it
# in the S3 record. It copies no other file: s3_box_copy.py copy would delete the optimizer files of the trainer.
# It ends when S3 holds the head final of <k> and elisa has the 2 scores of <k>. For a parity check: BOX_H is its folder on
# the box, DEST its folder on elisa, and S3=no (no copy to S3: the keys of the run hold the first head).
# v2 (2026-12-15, phase 2 of the d192h8 run: 3 scores a stop): LABELS is the list of the score labels of a stop
# (default "b4 b4_c1024"; phase 2: "b4 b4_c8192 b4_c1024"). It ends when elisa has a summary for each label.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> [LABELS="b4 b4_c8192 b4_c1024"] setsid -f nohup bash pull_head_box_v2.sh <k> >> <log> 2>&1 < /dev/null
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"; SLEEP="${SLEEP:-180}"; SHA="${SHA:-5642826f}"
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; H="${BOX_H:-/workspace/cf513}"; L="${DEST:-$CF/$RUN}"; S3="${S3:-yes}"; PY=/home/jupyter/rnd/.venv/bin/python3
LABELS="${LABELS:-b4 b4_c1024}"; NL=$(wc -w <<< "$LABELS")
XS="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p "$L/logs_box_${LABEL}_${K}k" "$L/heads" "$L/results_box" "$L/eval"
log "start: the ${K}k stop of $RUN from $LABEL, a poll each $SLEEP s"
while :; do
  BOX=$BOX PORT=$PORT bash "$CF/runner/key_heal.sh" > /dev/null 2>&1 || true
  timeout 600 rsync -a --include="head_${K}k.log" --exclude='head_*.log' -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box_${LABEL}_${K}k/" < /dev/null || log "pull of logs failed"
  timeout 900 rsync -a --include='*/' --include="*_${K}k_resblock*_final.pth" --include='*.csv' --include='*.done' --exclude='*' \
    -e "$XS" "$BOX:$H/$RUN/heads/" "$L/heads/" < /dev/null || log "pull of heads failed"
  timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/results/" "$L/results_box/" < /dev/null || log "pull of results failed"
  timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
    -e "$XS" "$BOX:$H/$RUN/eval/" "$L/eval/" < /dev/null || log "pull of eval failed"
  if [ "$S3" = no ]; then ls "$L"/heads/checkpoints/*_"${K}"k_resblock*_final.pth > /dev/null 2>&1; s3=$?; else
  timeout 1200 "$PY" - "$T" "$RUN" "$BOX" "$PORT" "$H" "$L/s3_box_record.tsv" "$K" <<'PYTHON'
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
names = [n for n in S.head_finals(run, box.run(f"ls {folder}").stdout.split()) if f"_{k}k_resblock" in n]
for name in names:
    key = f"manual/cf_runs/cf-513/{run}/heads/{name}"
    if key not in done and S.copy_file(box, client, key, f"{folder}/{name}", log):
        with open(record, "a") as f:
            f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")
        done.add(key)
sys.exit(0 if names and all(f"manual/cf_runs/cf-513/{run}/heads/{n}" in done for n in names) else 3)
PYTHON
  s3=$?; fi; n=0
  for c in $LABELS; do [ -s "$L/eval/${K}k/${c}_$SHA/gift_eval_results/summary.txt" ] && n=$((n + 1)); done
  log "poll: head final in $([ "$S3" = no ] && echo "$L" || echo S3): $([ "$s3" = 0 ] && echo yes || echo no), scores of ${K}k on elisa: $n of $NL, $(grep -h -E '^\[ *[0-9]+\]' "$L/logs_box_${LABEL}_${K}k/head_${K}k.log" 2> /dev/null | tail -n 1 | cut -c1-80)"
  [ "$s3" = 0 ] && [ "$n" = "$NL" ] && { log "end: the stop is complete"; exit 0; }
  sleep "$SLEEP"
done
