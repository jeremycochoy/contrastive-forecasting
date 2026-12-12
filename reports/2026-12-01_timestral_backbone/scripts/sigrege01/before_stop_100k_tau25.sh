#!/bin/bash
# The checks before the stop of timestral_w4096_tau25_cw1 after its 100k save (cf#513, run_dropkey_brief.md):
#   1. Each 30 s: wait until the 100k backbone and its optimizer file of the newest start exist on the box and both
#      load (torch.load on the CPU).
#   2. S3: copy the pair now (s3_box_copy.py copy --stops 100, the keep list of the puller), then the pair check
#      (s3_pair_check.py: download from S3 to elisa, md5 = ETag, the backbone loads, the optimizer file gives step).
#   3. The comments on PR #518 and issue #513 after 2026-12-05 12:30 UTC with no agent attribution line (the user
#      can write from the login jeremycochoy or jeremycochoy-agent).
# It does not stop the trainer: the runner reads the comments, then stops it.
#   bash before_stop_100k_tau25.sh
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513
RUN=timestral_w4096_tau25_cw1
BOX=root@76.100.228.184; PORT=25099
R=/workspace/cf513/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
while :; do
  out=$(timeout 120 ssh -n -p "$PORT" $O "$BOX" "cd $R/checkpoints 2>/dev/null || exit 3
for opt in \$(ls -r ${RUN}_r[0-9]*_100k_optimizer.pth ${RUN}_100k_optimizer.pth 2>/dev/null); do
  bb=\${opt%_optimizer.pth}.pth
  OMP_NUM_THREADS=1 python3 -c \"
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print(sys.argv[1], 'step', s['step'])\" \$bb \$opt 2>/dev/null && break
done; grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1 | cut -c1-12" 2>/dev/null)
  if grep -q ' step 100000' <<< "$out"; then log "the 100k pair loads on the box: $(head -n 1 <<< "$out"); trainer at $(tail -n 1 <<< "$out")"; break; fi
  sleep 30
done
cd "$CF" || exit 2
timeout 1800 /home/jupyter/rnd/.venv/bin/python3 tools_sigrege01/s3_box_copy.py copy "$RUN" "$BOX" "$PORT" --stops "100" \
  --box-h /workspace/cf513 --record "$CF/$RUN/s3_box_record.tsv" --card cf-513 --keep-optimizer "75,100,125,150,166" \
  --folder checkpoints 2>&1
timeout 1800 /usr/bin/python3 tools_sigrege01/s3_pair_check.py "$RUN" 100 "$CF/code_731e47d3" "${RUN}_r2" 2>&1 \
  | tee "$CF/$RUN/s3_pair_check_100k.txt" | tail -n 4
log "comments with no agent attribution line after 2026-12-05T12:30:00Z (none: no line below):"
for n in 518 513; do
  gh api "repos/jeremycochoy/contrastive-forecasting/issues/$n/comments" --paginate \
    --jq ".[] | select(.created_at > \"2026-12-05T12:30:00Z\" and ((.body | startswith(\"«Agent\")) | not)) | \"#$n \(.id) \(.user.login) \(.created_at): \(.body[0:300])\"" 2>&1
done
log "checks done: the runner stops the trainer now"
