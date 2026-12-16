#!/bin/bash
# cf#513, 2026-12-15: the start of phase 2 (timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k) on cf-513ah right after
# the end of the d192h8 run (the order of the orchestrator of about 13:30 UTC: no idle GPU on cf-513ah). In order:
#   1. wait for the phase-2 code: CODE in run.env of $CF/box_train/<run> names a snapshot code_<sha8> (not code_PHASE2),
#      $L/code_<sha8>_cf-513ah.log has MATCH, and the box has setup_done_<run> (setup_box.sh);
#   2. wait for the 80k pair of d192h8 in S3 (the elisa record of its puller), then for the end of its trainer on
#      cf-513ah (no train.py runs);
#   3. check the init file of the FLAGS: the 80k backbone of d192h8 on the box has the md5 of its S3 ETag;
#   4. start_trainer_only.sh of phase 2 (KEEP 10,20,40,60,80, the saves 5 to 80), then the first lines of its log.
# Each step prints one line. A failure prints ABORT and ends the script.
#   setsid -f nohup bash start_phase2.sh >> $CF/phase2/logs/start_phase2.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; PY=/home/jupyter/rnd/.venv/bin/python3; H=/workspace/cf513
P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; R1=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k
BOX=root@182.165.181.89; PORT=40006; ID=65993655; LABEL=cf-513ah; L=$CF/phase2/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 300 ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) phase2: $*"; }
mkdir -p "$L"
log "start: wait for the phase-2 code, the 80k pair of $R1 in S3 and the end of its trainer"
# 1. the code
said=""
while :; do
  code=$(sed -n 's#^CODE=/workspace/cf513/\(code_[0-9a-f]\{8\}\)$#\1#p' "$CF/box_train/$P2/run.env")
  if [ -n "$code" ] && grep -q " MATCH" "$L/${code}_$LABEL.log" 2> /dev/null \
     && [ "$(x "cut -d' ' -f1-2 $H/setup_done_$P2 2> /dev/null")" = "run $P2" ]; then break; fi
  [ -n "$said" ] || { log "wait: the phase-2 code (run.env CODE '${code:-code_PHASE2}'), its MATCH log or setup_done_$P2"; said=1; }
  sleep 60
done
log "the code $code: MATCH on $LABEL, setup_done_$P2 on the box"
# 2. the 80k pair in S3, then the end of the trainer of d192h8
until grep -q -E "/${R1}_r[0-9]+_80k_optimizer\.pth$" "$CF/$R1/s3_box_record.tsv" 2> /dev/null \
      && grep -q -E "/${R1}_r[0-9]+_80k\.pth$" "$CF/$R1/s3_box_record.tsv" 2> /dev/null; do sleep 30; done
log "the 80k pair of $R1 is in S3"
while x "pgrep -f 'python3 .*/[t]rain[.]py ' > /dev/null"; do sleep 15; done
log "no trainer runs on $LABEL"
# 3. the init file
init=$(sed -n 's/.*--init-from \([^ ]*\).*/\1/p' "$CF/box_train/$P2/run.env" | head -n 1)
m=$(x "md5sum $init" | cut -d' ' -f1)
e=$("$PY" - "$R1" "$(basename "$init")" << 'EOF'
import sys
import boto3
run, name = sys.argv[1:]
print(boto3.client("s3", region_name="us-west-2").head_object(Bucket="model.artifacts", Key=f"manual/cf_runs/cf-513/{run}/ckpt/{name}")["ETag"].strip('"'))
EOF
)
[ -n "$m" ] && [ "$m" = "$e" ] || { log "ABORT: the init file $init: md5 on the box '$m', S3 ETag '$e'"; exit 2; }
log "the init file $init: md5 $m = its S3 ETag"
# 4. the start
BOX=$BOX BOX_PORT=$PORT RUN=$P2 LABEL=$LABEL ID=$ID KEEP=10,20,40,60,80 SAVES="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" \
  bash "$CF/runner/start_trainer_only.sh" 2>&1 | while read -r line; do log "$line"; done
sleep 150
log "the first lines: $(x "grep -h -E 'init|resum|^\[ *[0-9]+\]|Error|error' $H/$P2/logs/train.log | head -n 8" | paste -sd'|' | cut -c1-900)"
log "end"
