#!/bin/bash
# cf#513, 2026-12-23 (the orders of the orchestrator of 01:35 and about 01:45 UTC: the 80k results of [F] and [F+Lrep] first, the
# [F+Lrep] 80k head on GPU 1 from the end of its trainer): logs/HOLD_gpu1 keeps GPU 1 free after the end of the [F+Lrep] trainer
# until its 80k pair is in S3 (the record of the elisa end copy). Then this script removes the file, and the dispatcher (PRIORITY:
# head:<[F+Lrep]>:80 before the other jobs that are ready) starts that head on GPU 1. If the pair is not in S3 60 min after the end
# of the trainer, the script removes the file and writes an event (no GPU idles for a long time).
#   setsid -f nohup bash hold_gpu1_av.sh >> logs/hold_gpu1_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@70.78.140.110; P=37502; H=/workspace/cf513
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) hold_gpu1: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
in_s3() {
  grep -q -E "/ckpt/${RUN}(_r[0-9]+)?_80k_optimizer\.pth$" "$CF/$RUN/s3_box_record.tsv" 2> /dev/null \
    && grep -q -E "/ckpt/${RUN}(_r[0-9]+)?_80k\.pth$" "$CF/$RUN/s3_box_record.tsv" 2> /dev/null
}
touch "$L/HOLD_gpu1"
log "start: logs/HOLD_gpu1 written, wait for the end of the [F+Lrep] trainer and its 80k pair in S3"
ended=""
while :; do
  if in_s3; then
    rm -f "$L/HOLD_gpu1"; ev "HOLD GPU 1 END: the [F+Lrep] 80k pair is in S3, GPU 1 takes the [F+Lrep] 80k head"; exit 0
  fi
  if [ -z "$ended" ] && [ "$(timeout 60 ssh -n $O -p $P $B "grep -c 'stop file, end' $H/$RUN/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; then
    ended=$(date +%s); log "the [F+Lrep] trainer has ended: wait for the 80k pair in S3 (60 min at most)"
  fi
  if [ -n "$ended" ] && [ $(( $(date +%s) - ended )) -gt 3600 ]; then
    rm -f "$L/HOLD_gpu1"; ev "HOLD GPU 1 END: no [F+Lrep] 80k pair in S3 60 min after the end of the trainer, GPU 1 takes the next job"; exit 0
  fi
  sleep 30
done
