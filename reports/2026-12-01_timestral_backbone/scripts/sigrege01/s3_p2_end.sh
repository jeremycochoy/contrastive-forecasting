#!/bin/bash
# cf#513, 2026-12-15: the end of the phase-2 trainer (timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k) on cf-513ah,
# after its 80k save: the S3 copies that the puller does not make, then the S3 complete check, as for stage one
# (s3_stage1_rest.sh). In order:
#   1. wait for the end of the trainer (supervise.log "stop file, end") and for the 80k pair in the S3 record;
#   2. one copy poll with the arguments of the puller (the pairs of the stops, the backbone of each save);
#   3. <run>[_r<n>]_final.pth and its optimizer file (copy_file: never to a key that holds an object; ETag = md5 on the box);
#   4. the losses CSV of each start: to elisa, the same md5 on both sides, then to <run>/logs/ in S3 (one PUT);
#   5. s3_complete_check.py on cf-513ah (--stops 5 to 80, --keep-optimizer 10 20 40 60 80).
#   setsid -f nohup bash s3_p2_end.sh >> $CF/recovery_1932/logs/s3_p2_end.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; T=$CF/tools_sigrege01; PY=/home/jupyter/rnd/.venv/bin/python3; H=/workspace/cf513
RUN=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; BOX=root@182.165.181.89; PORT=40006; L=$CF/$RUN
STOPS="$(seq -s ' ' 5 5 80)"; KEEP=10,20,40,60,80
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 120 ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) s3_p2_end: $*"; }
log "start: wait for the end of the trainer of $RUN and for its 80k pair in S3"
until grep -q -E "/${RUN}_(r[0-9]+_)?80k_optimizer\.pth$" "$L/s3_box_record.tsv" 2> /dev/null \
      && grep -q -E "/${RUN}_(r[0-9]+_)?80k\.pth$" "$L/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
until [ "$(x "grep -c 'stop file, end' $H/$RUN/logs/supervise.log")" = 1 ]; do sleep 30; done
log "the trainer ended and the 80k pair is in S3"
timeout 3600 "$PY" "$T/s3_box_copy.py" copy "$RUN" "$BOX" "$PORT" --stops "$STOPS" --box-h "$H" --record "$L/s3_box_record.tsv" \
  --card cf-513 --keep-optimizer "$KEEP" --every-save --folder checkpoints
timeout 600 rsync -a --include='*_losses.csv' --exclude='*' -e "ssh -p $PORT $O" "$BOX:$H/$RUN/checkpoints/" "$L/checkpoints/" < /dev/null \
  || log "the pull of the losses CSV failed"
"$PY" - "$T" "$RUN" "$BOX" "$PORT" "$H" "$L/s3_box_record.tsv" "$L/checkpoints" <<'PYTHON'
import hashlib
import os
import re
import sys
import time
T, run, target, port, h, record, local = sys.argv[1:]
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


names = box.run(f"ls {h}/{run}/checkpoints").stdout.split()
for name in sorted(n for n in names if re.fullmatch(re.escape(run) + r"(_r\d+)?_final(_optimizer)?\.pth", n)):
    key = f"{S.ckpt_prefix(run, 'cf-513')}/{name}"
    found = S.copy_file(box, client, key, f"{h}/{run}/checkpoints/{name}", log)
    log(f"{name}: {'in S3 with the bytes of the box file' if found else 'NOT IN S3'} {found}")
    if found:
        note(key)
for name in sorted(n for n in names if re.fullmatch(re.escape(run) + r"(_r\d+)?_losses\.csv", n)):
    path = os.path.join(local, name)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        log(f"{name}: empty or not on elisa: no copy")
        continue
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    if box.run(f"md5sum {h}/{run}/checkpoints/{name}").stdout.split()[:1] != [md5]:
        log(f"{name}: the md5 on elisa is not that of the box: no copy")
        continue
    key = f"manual/cf_runs/cf-513/{run}/logs/{name}"
    held = S.head(client, key)
    if held is None:
        with open(path, "rb") as f:
            client.put_object(Bucket=S.BUCKET, Key=key, Body=f)
        held = S.head(client, key)
    if held and held[1] == md5:
        note(key)
        log(f"{name}: in S3 at {key}, ETag {md5} = the md5 on elisa and on the box ({held[0]} bytes)")
    else:
        log(f"{name}: S3 holds other bytes at {key} ({held}); md5 {md5}")
PYTHON
log "the S3 complete check of $RUN on cf-513ah"
(cd "$CF" && timeout 1800 "$PY" "$T/s3_complete_check.py" "$RUN" "$BOX" "$PORT" --stops "$STOPS" --keep-optimizer "10 20 40 60 80" 2>&1); echo "rc $?"
log "end"
