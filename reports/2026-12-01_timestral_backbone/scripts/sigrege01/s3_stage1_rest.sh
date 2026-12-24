#!/bin/bash
# cf#513, 2026-12-15, the recovery after the crash of elisa (14:16-19:06 UTC), step 3 of run_recovery_after_crash_brief.md:
# the S3 copies of the rest of stage one (timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k) from cf-513ah, then its
# S3 complete check. The trainer ended at step 80,000 at 15:41:01 UTC; its puller stopped at the crash (S3 had the saves
# up to _r4_50k). In order:
#   1. the pairs 55k to 80k: s3_box_copy.py copy with --keep-optimizer 55..80 and --no-cleanup (no S3 object is deleted);
#   2. <run>_r4_final.pth and <run>_r4_final_optimizer.pth (copy_file, as end_align_cov.sh: never to a key that holds an
#      object; the ETag must equal the md5 on the box);
#   3. the losses CSV <run>_r4_losses.csv of cf-513ah (steps 15,001 to 80,000): to elisa, the same md5 on both sides,
#      then to s3://model.artifacts/manual/cf_runs/cf-513/<run>/logs/ in one PUT (ETag = md5), never over an object;
#   4. s3_complete_check.py on cf-513ah (--stops 5 to 80, --keep-optimizer of the puller: 10 20 40 60 80).
#   bash s3_stage1_rest.sh >> $CF/recovery_1932/logs/s3_stage1_rest.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; PY=/home/jupyter/rnd/.venv/bin/python3; H=/workspace/cf513
RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; STEM=${RUN}_r4; BOX=root@182.165.181.89; PORT=40006
L=$CF/$RUN; OUT=$CF/recovery_1932/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) s3_stage1: $*"; }
log "start: the S3 copies of the rest of $RUN from cf-513ah"
# 1. the pairs 55k to 80k
timeout 3600 "$PY" "$T/s3_box_copy.py" copy "$RUN" "$BOX" "$PORT" --stops "55 60 65 70 75 80" --keep-optimizer "55,60,65,70,75,80" \
  --box-h "$H" --record "$L/s3_box_record.tsv" --card cf-513 --folder checkpoints --no-cleanup
# 2. the files of the last step, 3. the losses CSV
timeout 600 rsync -a -e "ssh -p $PORT $O" "$BOX:$H/$RUN/checkpoints/${STEM}_losses.csv" "$L/checkpoints/" < /dev/null || log "the pull of the losses CSV failed"
"$PY" - "$T" "$RUN" "$STEM" "$BOX" "$PORT" "$H" "$L/s3_box_record.tsv" "$L/checkpoints/${STEM}_losses.csv" <<'PYTHON'
import hashlib
import sys
import time
T, run, stem, target, port, h, record, csv = sys.argv[1:]
sys.path.insert(0, T)
import boto3
import s3_box_copy as S
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {run}: {message}", flush=True)


def note(key):
    if key not in S.recorded(record):
        with open(record, "a") as f:
            f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")


for name in (f"{stem}_final.pth", f"{stem}_final_optimizer.pth"):
    key = f"{S.ckpt_prefix(run, 'cf-513')}/{name}"
    found = S.copy_file(box, client, key, f"{h}/{run}/checkpoints/{name}", log)
    log(f"{name}: {'in S3 with the bytes of the box file' if found else 'NOT IN S3'} {found}")
    if found:
        note(key)
name = csv.rsplit("/", 1)[1]
local = hashlib.md5(open(csv, "rb").read()).hexdigest()
remote = box.run(f"md5sum {h}/{run}/checkpoints/{name}").stdout.split()[:1]
if remote != [local]:
    raise SystemExit(f"{name}: md5 on elisa {local}, on the box {remote}: no copy")
key = f"manual/cf_runs/cf-513/{run}/logs/{name}"
held = S.head(client, key)
if held is None:
    with open(csv, "rb") as f:
        client.put_object(Bucket=S.BUCKET, Key=key, Body=f)
    held = S.head(client, key)
if held and held[1] == local:
    note(key)
    log(f"{name}: in S3 at {key}, ETag {local} = the md5 on elisa and on the box ({held[0]} bytes)")
else:
    log(f"{name}: S3 holds other bytes at {key} ({held}); md5 {local}")
PYTHON
# 4. the S3 complete check
log "the S3 complete check of $RUN on cf-513ah"
(cd "$CF" && timeout 1800 "$PY" "$T/s3_complete_check.py" "$RUN" "$BOX" "$PORT" --stops "$(seq -s ' ' 5 5 80)" \
  --keep-optimizer "10 20 40 60 80" 2>&1); echo "rc $?"
log "end"
