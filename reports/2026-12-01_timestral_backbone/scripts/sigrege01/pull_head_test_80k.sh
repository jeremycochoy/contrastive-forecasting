#!/bin/bash
# The elisa puller of the 80k head test of cf#513 (head_test_80k.sh on cf-513v, 2026-12-15; pull_head_test.sh for the 80k
# save and one head, d2z15k). Each SLEEP s it pulls the
# folder of the test head (head finals, losses CSVs), their eval folders (summary.txt, all_results.csv, score.log),
# their logs and results/score_*d2z* to $CF/<run>/head_test/, and copies each head final to
# s3://model.artifacts/manual/cf_runs/cf-513/<run>/heads/ (copy_file: never to a key that holds an object). It ends when
# S3 holds the 2 head finals and elisa has the 4 scores.
#   BOX=root@<ip> PORT=<port> setsid -f nohup bash pull_head_test.sh >> <log> 2>&1 < /dev/null
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; SLEEP="${SLEEP:-180}"
RUN=timestral_w8192_align_cov_rep0_d2z80k; CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; H=/workspace/cf513
L=$CF/$RUN/head_test_80k; PY=/home/jupyter/rnd/.venv/bin/python3
XS="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p "$L/logs" "$L/results"
log "start: the head schedule test of $RUN from $BOX -p $PORT, a poll each $SLEEP s"
while :; do
  for n in d2z15k; do
    timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --exclude='*' -e "$XS" \
      "$BOX:$H/$RUN/heads_$n/" "$L/heads_$n/" < /dev/null 2> /dev/null || true
    timeout 600 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --exclude='*' \
      -e "$XS" "$BOX:$H/$RUN/eval_$n/" "$L/eval_$n/" < /dev/null 2> /dev/null || true
  done
  timeout 300 rsync -a --include='head_80k_d2z15k.log' --include='head_test_80k.log' --include='head80_*' --exclude='*' -e "$XS" \
    "$BOX:$H/$RUN/logs/" "$L/logs/" < /dev/null || log "pull of logs failed"
  timeout 300 rsync -a --include='score_*80k_d2z15k*' --exclude='*' -e "$XS" "$BOX:$H/$RUN/results/" "$L/results/" < /dev/null \
    || log "pull of results failed"
  s3=0
  for n in d2z15k; do
    name=${RUN}_80k_resblock_${n}_final.pth; f=$L/heads_$n/checkpoints/$name
    [ -s "$f" ] || continue
    timeout 1200 "$PY" - "$T" "$BOX" "$PORT" "$H/$RUN/heads_$n/checkpoints/$name" "manual/cf_runs/cf-513/$RUN/heads/$name" \
      "$CF/$RUN/s3_box_record.tsv" <<'PYTHON' && s3=$((s3 + 1))
import sys, time
T, target, port, path, key, record = sys.argv[1:]
sys.path.insert(0, T)
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)
log = lambda m: print(time.strftime("%FT%TZ", time.gmtime()), m, flush=True)
held = S.copy_file(box, client, key, path, log)
if held is None:
    sys.exit(1)
done = open(record).read() if __import__("os").path.exists(record) else ""
if key not in done:
    with open(record, "a") as f:
        f.write(f"{time.strftime('%F %T')}\t{key}\n")
PYTHON
  done
  n=$(ls "$L"/eval_d2z15k/80k/*/gift_eval_results/summary.txt 2> /dev/null | wc -l)
  log "poll: $s3 of 1 test head final in S3, $n of 2 scores on elisa"
  [ "$s3" = 1 ] && [ "$n" = 2 ] && { log "end: the test is complete"; exit 0; }
  sleep "$SLEEP"
done
