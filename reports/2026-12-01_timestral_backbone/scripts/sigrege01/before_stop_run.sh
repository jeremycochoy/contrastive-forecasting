#!/bin/bash
# The checks before the stop of a run of cf#513 on its box (default cf-513f) after a save (before_stop_cw20.sh with
# the run, the keep list and the code as arguments; the stop orders of 2026-12-06 about 17:50 UTC and of 2026-12-07
# about 13:33 UTC, through the orchestrator: stop the run right after a save, with its optimizer pair in S3):
#   1. Each 30 s: wait until the backbone and the optimizer file of the save STEP (in thousands) of the newest start
#      exist on the box and both load (torch.load on the CPU).
#   2. S3: copy the pair now (s3_box_copy.py copy with the stops and the keep list of the puller: each 5k save, the
#      keep list KEEP), then the pair check (s3_pair_check.py: download from S3 to elisa, md5 = ETag, the
#      backbone loads, the optimizer file gives the step).
# It does not stop the trainer: the runner stops it.
#   [BOX=root@<ip> PORT=<port>] bash before_stop_run.sh <run> <step in thousands> <keep list, commas> <code folder of elisa>
set -uo pipefail
RUN="${1:?}"; K="${2:?}"; KEEP="${3:?}"; CODE="${4:?}"
CF=/home/jupyter/cf_runs/cf-513
BOX="${BOX:-root@195.139.71.84}"; PORT="${PORT:-50716}"   # cf-513f; the weight-100 run: BOX=root@75.91.40.84 PORT=51144 (cf-513i)
R=/workspace/cf513/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
while :; do
  out=$(timeout 120 ssh -n -p "$PORT" $O "$BOX" "cd $R/checkpoints 2>/dev/null || exit 3
for opt in \$(ls -r ${RUN}_r[0-9]*_${K}k_optimizer.pth ${RUN}_${K}k_optimizer.pth 2>/dev/null); do
  bb=\${opt%_optimizer.pth}.pth
  OMP_NUM_THREADS=1 python3 -c \"
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print(sys.argv[1], 'step', s['step'])\" \$bb \$opt 2>/dev/null && break
done; grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1 | cut -c1-12" 2>/dev/null)
  if grep -q " step ${K}000\$" <<< "$(head -n 1 <<< "$out")"; then log "the ${K}k pair loads on the box: $(head -n 1 <<< "$out"); trainer at $(tail -n 1 <<< "$out")"; break; fi
  sleep 30
done
stem=$(basename "$(head -n 1 <<< "$out" | cut -d' ' -f1)" "_${K}k.pth")
cd "$CF" || exit 2
timeout 1800 /home/jupyter/rnd/.venv/bin/python3 tools_sigrege01/s3_box_copy.py copy "$RUN" "$BOX" "$PORT" \
  --stops "$(seq -s ' ' 5 5 165) 166" --every-save --box-h /workspace/cf513 --record "$CF/$RUN/s3_box_record.tsv" --card cf-513 \
  --keep-optimizer "$KEEP" --folder checkpoints --heads 2>&1
timeout 1800 /usr/bin/python3 tools_sigrege01/s3_pair_check.py "$RUN" "$K" "$CODE" "$stem" 2>&1 \
  | tee "$CF/$RUN/s3_pair_check_${K}k.txt" | tail -n 4
log "checks done: the runner stops the trainer now"
