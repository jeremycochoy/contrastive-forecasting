#!/bin/bash
# The end of timestral_w4096_align_cov_rep1c on cf-513r, after its 3 scores of 166k (cf#513,
# run_align_cov_resume_brief.md). It stops no trainer, and it destroys no box:
#   1. one copy poll to S3 (the arguments of the puller), then the pair check of 166k from S3;
#   2. the elisa puller of the run and the box loops stop by PID;
#   3. <run>_r2_final.pth and its optimizer file go to S3. copy_file never writes to a key that holds an object. They go
#      after the stop of the puller, because the puller deletes each optimizer file that is not in its list;
#   4. the S3 complete check, each save from 0k to 166k, and the comparison of the objects of the first part (0k to 80k)
#      with the S3 listing before the resume.
#   BOX=root@<ip> PORT=<port> bash end_align_cov.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"
RUN=timestral_w4096_align_cov_rep1c; STEM=${RUN}_r2; CODE=8b6a790b; K=166
KEEP=10,25,50,75,80,100,125,150,166; STOPS="80 $(seq -s ' ' 85 5 165) 166"
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; L=$CF/$RUN; H=/workspace/cf513
D=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results/$RUN
PY=/home/jupyter/rnd/.venv/bin/python3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
XS="ssh -p $PORT $O"
log() { echo "$(date -u +%FT%TZ) end ${K}k: $*"; }
x() { timeout 120 ssh -n -p "$PORT" $O "$BOX" "$@"; }
x "pgrep -f '[t]rain[.]py .*--run-name|[t]rain_head[.]py |python3 .*/[s]core[.]py ' > /dev/null"; rc=$?
[ "$rc" -eq 1 ] || { log "ABORT: a trainer, a head or a score still runs, or no answer of the box (rc $rc)"; exit 2; }
for c in b4 b4_c1024 b4_mv; do
  [ -s "$L/eval/${K}k/${c}_$CODE/gift_eval_results/summary.txt" ] || { log "ABORT: no $c score of ${K}k on elisa"; exit 2; }
done
log "no trainer, no head and no score runs on the box, and elisa has the 3 scores of ${K}k"
# 1. the 166k pair and the head finals in S3, then the pair check
timeout 3600 "$PY" "$T/s3_box_copy.py" copy "$RUN" "$BOX" "$PORT" --stops "$STOPS" --box-h "$H" \
  --record "$L/s3_box_record.tsv" --card cf-513 --keep-optimizer "$KEEP" --every-save --folder checkpoints --heads
(cd "$CF" && timeout 1200 /usr/bin/python3 "$T/s3_pair_check.py" "$RUN" "$K" "$CF/code_$CODE" "$STEM") | tee "$D/s3_pair_check_${K}k.txt"
# 2. the puller and the box loops stop by PID
for p in $(pgrep -f 'pull_box[.]sh'); do
  [ "$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep '^RUN=' | cut -d= -f2)" = "$RUN" ] || continue
  kill "$p" && log "puller stopped by PID $p" | tee -a "$CF/logs/pull_$RUN.log"
done
x "cd $H/$RUN; for p in \$(pgrep -f '^bash (stop_at|follow_heads|score_loop|supervise)[.]sh'); do a=\$(ps -o args= -p \$p); kill \$p && echo \"\$(date -u +%FT%TZ) runner: \$a (PID \$p) stopped (the run ended at step ${K}000)\"; done | tee -a logs/end_of_run.log; sleep 2; echo \"left: \$(ps -eo args | grep -c -E '^(python3|bash (supervise|stop_at|follow_heads|score_loop)[.]sh)') python and loop processes; GPU \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)\""
# 3. the files of the last step
"$PY" - "$T" "$RUN" "$STEM" "$BOX" "$PORT" "$H" "$L/s3_box_record.tsv" <<'PYTHON' | tee "$CF/logs/s3_final_copy_$RUN.log"
import sys
import time
T, run, stem, target, port, h, record = sys.argv[1:]
sys.path.insert(0, T)
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {run}: {message}", flush=True)


for name in (f"{stem}_final.pth", f"{stem}_final_optimizer.pth"):
    key = f"{S.ckpt_prefix(run, 'cf-513')}/{name}"
    found = S.copy_file(box, client, key, f"{h}/{run}/checkpoints/{name}", log)
    log(f"{name}: {'in S3 with the bytes of the box file' if found else 'NOT IN S3'} {found}")
    if found and key not in S.recorded(record):
        with open(record, "a") as f:
            f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")
PYTHON
timeout 600 rsync -a -e "$XS" "$BOX:$H/$RUN/logs/" "$L/logs_box/" < /dev/null && log "box logs pulled"
# 4. the S3 complete check
{ echo "$(date -u +%FT%TZ) S3 complete check of $RUN after its last step, ${K}000 (cf-513r: the 80k pair and the _r2 saves 85k to ${K}k)"
  (cd "$CF" && timeout 1800 "$PY" "$T/s3_complete_check.py" "$RUN" "$BOX" "$PORT" --stops "$STOPS" --keep-optimizer "$KEEP" 2>&1); echo "rc $?"
  "$PY" - "$T" "$RUN" "$CF/align_cov_resume/s3_before_resume.tsv" "$D/s3_after_end.tsv" <<'PYTHON'
import re
import sys
T, run, before, after = sys.argv[1:]
sys.path.insert(0, T)
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
rows = {}
for page in client.get_paginator("list_objects_v2").paginate(Bucket=S.BUCKET, Prefix=f"manual/cf_runs/cf-513/{run}/"):
    for o in page.get("Contents", []):
        rows[o["Key"]] = (str(o["Size"]), o["ETag"].strip('"'), o["LastModified"].strftime("%FT%TZ"))
with open(after, "w") as f:
    f.writelines("\t".join((k, *v)) + "\n" for k, v in sorted(rows.items()))
old = [line.rstrip("\n").split("\t") for line in open(before) if line.strip()]
same = sum(rows.get(k) == tuple(v) for k, *v in old)
print(f"the S3 objects of the first part (0k to 80k): {same} of {len(old)} have the key, the size, the ETag and the time of "
      f"the listing before the resume (s3_before_resume.tsv)")
steps = sorted({int(m.group(1)) for k in rows if (m := re.search(re.escape(run) + r"(?:_r2)?_(\d+)k\.pth$", k))})
want = {0, 1, 166} | set(range(5, 166, 5))
print(f"backbones in S3: {len(steps)} saves from {steps[0]}k to {steps[-1]}k, missing: {sorted(want - set(steps)) or 'none'}")
print(f"S3 objects of the run now: {len(rows)} (s3_after_end.tsv)")
PYTHON
} | tee "$D/s3_complete_check_${K}k.txt"
log "done"
