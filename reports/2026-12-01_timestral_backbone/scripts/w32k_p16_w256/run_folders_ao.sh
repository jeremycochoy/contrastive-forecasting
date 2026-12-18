#!/bin/bash
# cf#513, 2026-12-17: the run folders of runs A and B on the head box cf-513ao (no trainer there): box_train/<run>/ of elisa to
# /workspace/cf513/<run>/ with the md5 of the tree on both sides, the folders checkpoints, logs and heads, and head_sampler.sh.
# The dispatcher jobs_an.sh of cf-513ao (SEED=1) then puts each save pair from S3 in checkpoints/ before its head.
#   bash run_folders_ao.sh >> logs/run_folders_ao.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_p16; H=/workspace/cf513; B=root@174.7.170.96; P=42914
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
log() { echo "$(date -u +%FT%TZ) run_folders_ao: $*"; }
for RUN in timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k; do
  timeout 60 ssh -n $O -p $P $B "[ ! -e $H/$RUN ]" || { log "FAIL: $H/$RUN exists on the box"; exit 2; }
  timeout 600 rsync -a -e "ssh -p $P $O" "$CF/box_train/$RUN/" "$B:$H/$RUN/" < /dev/null || { log "FAIL: rsync of $RUN"; exit 2; }
  a=$(cd "$CF/box_train/$RUN" && bash -c "$SUMS"); b=$(timeout 120 ssh -n $O -p $P $B "cd $H/$RUN && $SUMS")
  [ -n "$b" ] && [ "$a" = "$b" ] || { log "FAIL: $RUN md5 elisa $a box $b"; exit 2; }
  timeout 60 ssh -n $O -p $P $B "mkdir -p $H/$RUN/checkpoints $H/$RUN/logs $H/$RUN/heads"
  log "$RUN: md5 of the tree MATCH $a; checkpoints, logs and heads made"
done
scp -q $O -P $P "$W/head_sampler.sh" "$B:$H/head_sampler.sh" && log "head_sampler.sh: $(timeout 60 ssh -n $O -p $P $B "md5sum $H/head_sampler.sh" | cut -c1-32) (elisa $(md5sum < "$W/head_sampler.sh" | cut -c1-32))"
log "end"
