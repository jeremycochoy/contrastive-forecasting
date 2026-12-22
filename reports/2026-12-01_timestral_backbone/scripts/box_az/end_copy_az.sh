#!/bin/bash
# cf#513, 2026-12-22: end_copy_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22: end_copy_aw.sh of box_aw for cf-513az (run_ablation_brief.md): the box, the port, the folder, and the optimizer files of the 4 stops 10 20 40 80 (the brief) change.
# cf#513, 2026-12-22: end_copy_av.sh of box_av for cf-513aw ([SC64] and [SC128b], run_box_aw_blue_small_brief.md): only the box, the port and the folder change. The text of end_copy_av.sh: end_copy_as.sh of box_as. The text of end_copy_as.sh: end_copy_ar.sh of box_ar. The text of
# end_copy_aq.sh, with the _final files of a resumed run (<run>_r<n>_final.pth, end_copy_ap_r2.sh of w32k_p16): end_copy_ap.sh for
# cf-513aq (the fb32 run). The text of end_copy_ap.sh: end_copy_an.sh for cf-513ap. The text of end_copy_am.sh: fast_end_copy.sh of scratch_b256 for cf-513am (run_w32k_ramp_brief.md: each save to S3 as the 8k runs). The
# text of fast_end_copy.sh: the end of a trainer of cf-513aj with little credit (zero near 16:20 UTC, the orchestrator: "both
# trainers to 80k with the 80k pairs in S3"). The elisa puller copies each 10 min. This loop polls each 30 s from the
# 80k optimizer file on the box: then it runs the S3 copy of the puller (s3_box_copy.py copy, the same arguments: the 80k
# pair), and it copies the 2 _final files of train.py (s3_box_copy.copy_file: never to a key that holds an object, the
# ETag checked), until the S3 record of the run has the 80k pair and the 2 _final files. Then an event line. When the
# trainer has ended with no _final files on the box, the event says so.
#   setsid -f nohup bash fast_end_copy.sh <run> >> logs/fast_end_copy_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${1:?}"; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; H=/workspace/cf513
AJ=root@173.33.226.238; AJP=22789; PY=/home/jupyter/rnd/.venv/bin/python3; REC=$CF/$RUN/s3_box_record.tsv
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) fast_end_copy $RUN: $*"; }
have() { grep -q -E "/ckpt/${RUN}(_r[0-9]+)?_$1\.pth$" "$REC" 2> /dev/null; }
log "start: wait for the 80k optimizer file on the box"
until timeout 60 ssh -n $O -p $AJP $AJ "ls $H/$RUN/checkpoints/ | grep -q -E '^${RUN}(_r[0-9]+)?_80k_optimizer[.]pth\$'"; do sleep 30; done
log "the 80k pair is on the box"
for i in $(seq 1 60); do
  have 80k && have 80k_optimizer || timeout 1200 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" copy "$RUN" "$AJ" "$AJP" \
    --stops "5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" --box-h "$H" --record "$REC" --card cf-513 \
    --keep-optimizer 10,20,40,80 --every-save --folder checkpoints 2>&1 | tail -n 4
  timeout 1200 "$PY" - "$RUN" "$AJ" "$AJP" "$REC" << 'PYEOF'
import re
import sys
import time
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
run, target, port, record = sys.argv[1:]
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)
folder = f"/workspace/cf513/{run}/checkpoints"
names = box.run(f"ls {folder}").stdout.split()
done = S.recorded(record)
for name in (n for n in names if re.fullmatch(re.escape(run) + r"(?:_r\d+)?_final(?:_optimizer)?\.pth", n)):   # a resume: <run>_r<n>_final
    key = f"manual/cf_runs/cf-513/{run}/ckpt/{name}"
    if key in done:
        continue
    if S.copy_file(box, client, key, f"{folder}/{name}", lambda m: print(f"{time.strftime('%FT%TZ', time.gmtime())} {run}: {m}", flush=True)):
        with open(record, "a") as f:
            f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")
PYEOF
  if have 80k && have 80k_optimizer && have final && have final_optimizer; then
    log "the 80k pair and the 2 _final files are in S3"
    echo "$(date -u +%FT%TZ) RUN END IN S3 $RUN: the 80k pair and the 2 _final files (fast_end_copy.sh)" >> "$L/events.log"
    exit 0
  fi
  if have 80k && have 80k_optimizer && timeout 60 ssh -n $O -p $AJP $AJ "grep -q 'stop file, end' $H/$RUN/logs/supervise.log && ! ls $H/$RUN/checkpoints/ | grep -q _final"; then
    log "the 80k pair is in S3; the trainer ended with no _final file on the box"
    echo "$(date -u +%FT%TZ) RUN END IN S3 $RUN: the 80k pair; no _final file on the box (fast_end_copy.sh)" >> "$L/events.log"
    exit 0
  fi
  sleep 30
done
log "no end in S3 after 60 tries"
