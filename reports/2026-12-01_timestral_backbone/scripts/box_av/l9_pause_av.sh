#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of 07:55 UTC, money): the [L9] trainer on cf-513bd stops right after its 80k save
# (stop_at.sh with STOP_K=80 on the box), and the run resumes later from that save on a new box. This script waits for the end of the
# trainer (supervise.log: "stop file, end"), then for the 80k pair in the S3 record of the elisa puller (--keep-optimizer
# 10,20,40,80,130), and writes the event L9 PAUSE IN S3 with the S3 objects of the stops (the backbones and the optimizer files).
#   setsid -f nohup bash l9_pause_av.sh >> logs/l9_pause_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
B=root@66.109.25.92; P=61153; H=/workspace/cf513/$RUN; REC=$CF/$RUN/s3_box_record.tsv
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) l9_pause: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
have() { grep -q -E "/ckpt/${RUN}(_r[0-9]+)?_$1\.pth$" "$REC" 2> /dev/null; }
log "start: wait for the end of the trainer after its 80k save"
until [ "$(timeout 60 ssh -n $O -p $P $B "grep -c 'stop file, end' $H/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 60; done
end=$(timeout 60 ssh -n $O -p $P $B "tail -n 2 $H/logs/supervise.log | paste -sd'|'; tail -n 2 $H/logs/stop_at_80k.log | paste -sd'|'")
log "the trainer has ended: $end"
until have 80k && have 80k_optimizer; do sleep 60; done
objs=$(for k in 10 20 40 80; do for s in "" _optimizer; do have "${k}k$s" && printf '%s ' "${k}k$s"; done; done)
ev "L9 PAUSE IN S3 [L9]: the trainer stopped after its 80k save ($end). In S3: $objs"
