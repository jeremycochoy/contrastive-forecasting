#!/bin/bash
# cf#513, 2026-12-23 (the orders of the orchestrator of about 14:10, 14:30 and 14:40 UTC, the paper first): phase 2 of cf-513bg, heads only
# 14:4x UTC (the user: the GRU first, then the 9+9, blue seed 3 last): the [L9] heads first.
# (jobs_box3.sh with HEADS_ONLY=1: the scores of these heads run on cf-513be and cf-513bh, score_queue_av.sh). It waits for
# the check of the local copy (ready_bg.sh: READY_cf-513bg with "READY: all sha256", the event COPY DONE cf-513bg), then it stops the
# dispatcher of phase 1 (the [F] 40k scores) by PID and starts jobs_box2.sh again with the order: the heads of blue seed 3 (10k, 20k,
# 40k, as their saves come, each with its 3 scores), then the [L9] heads (20k, 40k, 80k, 130k, each with its 3 scores), then the
# remaining [F] 40k scores. The score that runs at that time goes on (BUSY_INIT). The heads read the local copy (run.env of each
# folder on the box: --data-root /workspace/gift). SEED=1: the saves come from S3.
#   setsid -f nohup bash bg_phase2_av.sh >> logs/bg_phase2_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
B=root@72.19.63.172; P=50255
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
LB=ts,ts_c8192,ts_c1024
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) bg_phase2: $*"; }
log "start: wait for the checked local copy"
until grep -q '^.* READY: all sha256' "$L/READY_cf-513bg" 2> /dev/null; do
  grep -q 'COPY CHECK FAIL cf-513bg' "$L/events.log" 2> /dev/null && { log "the copy check failed: no phase 2"; exit 2; }
  sleep 60
done
log "READY: $(cut -c1-80 "$L/READY_cf-513bg")"
old=$(for p in $(pgrep -f 'jobs_box2.sh'); do tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513bg$' && [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] && echo "$p"; done)
[ -n "$old" ] && { kill $old; log "the dispatcher of phase 1 stopped (PID $old)"; }
sleep 5
busy=""
lab=$(timeout 60 ssh -n $O -p $P $B "pgrep -af '^bash score_one.sh 40 ' | head -n 1 | awk '{print \$NF}'")
[ -n "$lab" ] && busy="0=score:$R0:40:$lab:1bf9dba2"
log "running at the switch: ${busy:-nothing}"
PR=""
for k in 20 40 80 130; do PR="$PR head:$L9:$k"; done
for k in 10 20 40 80; do PR="$PR head:$C3:$k"; done
cd "$W" && BOX=$B PORT=$P LABEL=cf-513bg GPUS="0" JOB_STOPS="10 20 40 80 130" SEED=1 HEADS_ONLY=1 \
  RUNS="$C3:x:32768:$LB $L9:x:32768:$LB $R0:x:32768:$LB" RUN_STOPS="$C3=10,20,40,80 $L9=20,40,80,130 $R0=40" \
  QUEUE="$L9:20 $L9:40 $L9:80 $L9:130 $C3:10 $C3:20 $C3:40 $C3:80" PRIORITY="${PR# }" BUSY_INIT="$busy" \
  setsid -f nohup bash jobs_box3.sh >> "$L/jobs_bg.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) BG PHASE 2: the dispatcher of cf-513bg runs only heads: [L9] (20k, 40k, 80k, 130k), then blue seed 3 (10k, 20k, 40k, 80k), the local copy, busy at the start: ${busy:-nothing}" >> "$L/events.log"
log "end"
