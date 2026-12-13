#!/bin/bash
# One stop of a run of cf#513 on a head box: this second box trains the head of the save <k> and makes its 2 scores, and
# the trainer goes on with no pause on its own box. After setup_new_box.sh of the run on the head box:
#   1. the pair of <k> goes from S3 to checkpoints/ (s3_box_copy.py seed: each file has the size and the ETag of S3);
#   2. follow_heads.sh and score_loop.sh start with STOPS=<k>: the same files as in the pause method.
# It refuses a box with no setup_done_<run>, and a box where a head, a score or a trainer runs.
# The parity check of a head box runs in its own folder: BOX_H=/workspace/cf513/parity_<k>k, made from the run folder of
# the box (run.env, score.env and the scripts), so that its files never mix with the files of the run.
#   BOX=root@<ip> PORT=<port> RUN=<run> LABEL=<label> [BOX_H=<folder>] bash head_box_start.sh <k>
set -uo pipefail
K="${1:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; RUN="${RUN:?}"; LABEL="${LABEL:?}"
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; H="${BOX_H:-/workspace/cf513}"; PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 300 ssh -n -p "$PORT" $O "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
if [ "$H" != /workspace/cf513 ]; then   # the folder of a parity check: a copy of the run folder with no file of a run
  x "set -e; [ ! -e $H ]; mkdir -p $H/$RUN; cd /workspace/cf513/$RUN; cp -p run.env score.env follow_heads.sh head_lookahead.py score_loop.sh $H/$RUN/; cp -p /workspace/cf513/setup_done_$RUN $H/" || { log "ABORT: $H exists, or no copy of the run folder"; exit 2; }
fi
[ "$(x "cut -d' ' -f1-2 $H/setup_done_$RUN 2> /dev/null")" = "run $RUN" ] || { log "ABORT: no setup_done_$RUN"; exit 2; }
x "pgrep -f 'python3 .*/([t]rain|[t]rain_head|[s]core)[.]py ' > /dev/null"; rc=$?
[ "$rc" = 1 ] || { log "ABORT: a job runs on the box, or no answer (rc $rc)"; exit 2; }
x "[ ! -e /workspace/cf513/$RUN/trainer.pid ] && [ ! -e /workspace/cf513/$RUN/logs/train.log ]" || { log "ABORT: a trainer ran on this box: not a head box"; exit 2; }
# The box trains no backbone: each .pth of checkpoints/ is a copy from S3 for an earlier stop, which is complete.
x "for p in \$(pgrep -f '^bash score_loop[.]sh'); do kill \$p && echo \"\$(date -u +%FT%TZ) score loop of an earlier stop stopped by PID \$p\"; done; cd $H/$RUN/checkpoints 2> /dev/null && rm -fv *.pth | sed 's/^/copy of an earlier stop /'; true"
timeout 1200 "$PY" "$T/s3_box_copy.py" seed "$RUN" "$BOX" "$PORT" --step "$K" --folder checkpoints --card cf-513 --box-h "$H" || { log "ABORT: the pair of ${K}k is not on the box"; exit 2; }
"$PY" - "$RUN" "$K" <<'PYTHON' > /tmp/s3_md5_$$.txt
import sys
import boto3
run, k = sys.argv[1:]
s3 = boto3.client("s3", region_name="us-west-2")
for page in s3.get_paginator("list_objects_v2").paginate(Bucket="model.artifacts", Prefix=f"manual/cf_runs/cf-513/{run}/ckpt/"):
    for o in page.get("Contents", []):
        name = o["Key"].rsplit("/", 1)[1]
        if name.endswith(f"_{k}k.pth") or name.endswith(f"_{k}k_optimizer.pth"):
            print(o["ETag"].strip('"'), name)
PYTHON
x "cd $H/$RUN/checkpoints && md5sum *.pth" | awk '{print $1, $2}' | sort -k2 > /tmp/box_md5_$$.txt; sort -k2 -o /tmp/s3_md5_$$.txt /tmp/s3_md5_$$.txt
cat /tmp/box_md5_$$.txt; cmp -s /tmp/box_md5_$$.txt /tmp/s3_md5_$$.txt && log "the md5 of both files of the ${K}k pair on the box = their S3 ETag" || { log "ABORT: an md5 on the box is not the S3 ETag"; rm -f /tmp/s3_md5_$$.txt /tmp/box_md5_$$.txt; exit 2; }
rm -f /tmp/s3_md5_$$.txt /tmp/box_md5_$$.txt
x "cd $H/$RUN && ls -la checkpoints && mkdir -p logs heads results eval && (STOPS=$K setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) && (STOPS=$K setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); sleep 75; tail -n 3 logs/follow_heads.log | cut -c1-200; tail -n 1 logs/score_loop.log; head -n 2 logs/head_${K}k.log; pgrep -af 'python3 .*/[t]rain_head[.]py ' | cut -c1-120; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"
log "the head of ${K}k and its score loop started"
