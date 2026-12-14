#!/bin/bash
# The head of the last stop K of a run of the second stage of cf#513 on its own trainer box, after the trainer ends (the
# order of the orchestrator of 2026-12-14: the 80k heads on cf-513u and cf-513y themselves, from the local copy, with the
# head speed code). head_box_start.sh refuses a box where a trainer ran, so this script:
#   1. checks that the trainer ended (the stop file of stop_at.sh, no train.py process), that the pair of K is in
#      checkpoints/ with the md5 of its S3 ETag, and that the box holds NEW_CODE with the md5 of elisa
#      (head_boxes/logs/code_<sha8>_<label>.log has MATCH);
#   2. sets in run.env HEAD_FLAGS="--covariates --data-root /workspace/gift", no HEAD_LOOKAHEAD, HEAD_CODE=NEW_CODE, and in
#      score.env SCORE_CODE=NEW_CODE;
#   3. starts follow_heads.sh and score_loop.sh with STOPS=K in the run folder, then pull_head_box.sh K on elisa.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> [NEW_CODE=/workspace/cf513/code_04a7ce72] bash trainer_box_head_start.sh <K>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"
NEW_CODE="${NEW_CODE:-/workspace/cf513/code_04a7ce72}"; SHA=$(basename "$NEW_CODE"); SHA=${SHA#code_}
CF=/home/jupyter/cf_runs/cf-513; R=/workspace/cf513/$RUN; PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 300 ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
logdir() { case "$RUN" in timestral_w8192_align_rep1c_cov_d2z80k) echo "$CF/stage2_box/logs" ;; *) echo "$CF/stage2_rep0/logs" ;; esac; }
c=$CF/head_boxes/logs/code_${SHA}_$LABEL.log
grep -q "MATCH" "$c" 2> /dev/null && ! grep -q "MISMATCH" "$c" || { log "ABORT: no checked copy of $NEW_CODE on the box ($c)"; exit 2; }
x "[ -e $R/stop ] && ! pgrep -f 'python3 .*/[t]rain[.]py ' > /dev/null" || { log "ABORT: the trainer has not ended (no stop file, or a train.py process)"; exit 2; }
x "pgrep -f 'python3 .*/([t]rain_head|[s]core)[.]py ' > /dev/null" && { log "ABORT: a head or a score runs on the box"; exit 2; }
x "cd $R/checkpoints && md5sum ${RUN}_${K}k.pth ${RUN}_${K}k_optimizer.pth" | awk '{print $1, $2}' | sort -k2 > /tmp/box_md5_$$.txt
"$PY" - "$RUN" "$K" <<'PYTHON' | sort -k2 > /tmp/s3_md5_$$.txt
import sys
import boto3
run, k = sys.argv[1:]
s3 = boto3.client("s3", region_name="us-west-2")
for name in (f"{run}_{k}k.pth", f"{run}_{k}k_optimizer.pth"):
    h = s3.head_object(Bucket="model.artifacts", Key=f"manual/cf_runs/cf-513/{run}/ckpt/{name}")
    print(h["ETag"].strip('"'), name)
PYTHON
cat /tmp/box_md5_$$.txt
if [ -s /tmp/box_md5_$$.txt ] && cmp -s /tmp/box_md5_$$.txt /tmp/s3_md5_$$.txt; then
  log "the md5 of both files of the ${K}k pair on the box = their S3 ETag"
else
  log "ABORT: an md5 of the ${K}k pair is not its S3 ETag (or no pair in S3 yet)"; rm -f /tmp/box_md5_$$.txt /tmp/s3_md5_$$.txt; exit 2
fi
rm -f /tmp/box_md5_$$.txt /tmp/s3_md5_$$.txt
set_code=$(x "cd $R && sed -i -e 's#^HEAD_FLAGS=.*#HEAD_FLAGS=\"--covariates --data-root /workspace/gift\"#' -e 's#^HEAD_LOOKAHEAD=.*#HEAD_LOOKAHEAD=#' run.env && { grep -q '^HEAD_CODE=' run.env && sed -i 's#^HEAD_CODE=.*#HEAD_CODE=$NEW_CODE#' run.env || echo 'HEAD_CODE=$NEW_CODE' >> run.env; } && sed -i 's#^SCORE_CODE=.*#SCORE_CODE=$NEW_CODE#' score.env && grep -h -E '^(HEAD_FLAGS|HEAD_LOOKAHEAD|HEAD_CODE|SCORE_CODE)=' run.env score.env | paste -sd' '")
log "run.env and score.env: $set_code"
grep -q "HEAD_CODE=$NEW_CODE" <<< "$set_code" && grep -q "SCORE_CODE=$NEW_CODE" <<< "$set_code" && grep -q -- "--data-root /workspace/gift" <<< "$set_code" \
  || { log "ABORT: the change of run.env or score.env failed"; exit 2; }
x "cd $R && mkdir -p logs heads results eval && (STOPS=$K setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) && (STOPS=$K setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); sleep 75; tail -n 3 logs/follow_heads.log | cut -c1-220; tail -n 1 logs/score_loop.log; head -n 2 logs/head_${K}k.log; pgrep -af 'python3 .*/[t]rain_head[.]py ' | cut -c1-200; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"
BOX=$BOX PORT=$PORT RUN=$RUN LABEL=$LABEL SHA=$SHA setsid -f nohup bash "$CF/runner/pull_head_box.sh" "$K" >> "$(logdir)/pull_${K}k_${LABEL}.log" 2>&1 < /dev/null
log "the head of ${K}k (code $SHA) and its score loop started; its puller logs to $(logdir)/pull_${K}k_${LABEL}.log"
