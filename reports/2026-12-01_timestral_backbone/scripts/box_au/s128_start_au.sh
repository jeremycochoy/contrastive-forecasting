#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): the start of [S128] from step 0 on GPU 0 of cf-513au, as soon as the box is READY (the
# local copy checked). s128_when_free_ar.sh of box_ar (cf-513ar) for this box, with no wait for a GPU of another job. In order:
#   1. wait for logs/READY_cf-513au (ready_au.sh: check_local_copy.py --sha256 PASS, the first 3 batches of the head stream = the Hub);
#   2. GPU 0 holds no process (2 checks, 30 s apart);
#   3. sphere_check_ar.py on GPU 0 with the FLAGS of [S128] (its first batch from the local copy): the context tokens of the forecaster
#      and f at the norm sqrt(128) = 11.31, e and the query tokens unchanged, a finite first step from init. At a FAIL: an event
#      line, no start;
#   4. start_au.sh <S128> 0 (setsid): the run folder and the code md5, the trainer, the OOM guard, the elisa puller (each save to S3,
#      the optimizer files of 10, 20, 40, 60, 80 and of the newest save), the first 600 steps (rate, data wait, peak), the 1k check;
#   5. watch_au.sh (NaN, EMERGENCY save, new starts, the stop rule) and end_copy_au.sh (the 80k pair and the 2 _final files in S3).
# The check of the resolved args (args_check_s128_au.py on the CPU of elisa: only width, heads and run_name differ from [S64]) ran
# before this script: logs/args_check_s128_au.txt.
#   setsid -f nohup bash s128_start_au.sh >> logs/s128_start_au.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs; H=/workspace/cf513; G=0; LABEL=cf-513au
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@159.48.242.3; P=51656
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) s128_start_au: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
grep -q '^args_check_s128_au: PASS' "$L/args_check_s128_au.txt" || { ev "S128 START ABORT: logs/args_check_s128_au.txt has no PASS"; exit 2; }
log "start: wait for READY_$LABEL"
until [ -s "$L/READY_$LABEL" ]; do
  grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { ev "S128 START ABORT: the check of the local copy failed"; exit 2; }
  sleep 15
done
log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
free=0
while [ "$free" -lt 2 ]; do
  n=$(xa "nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l; nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits" | paste -sd' ')
  if [ "${n%% *}" = 0 ] && [ "${n##* }" -lt 1000 ] 2> /dev/null; then free=$((free + 1)); else free=0; log "GPU $G: $n (processes, MiB used): wait"; fi
  sleep 30
done
log "GPU $G holds no process"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$W/runs/$S128/run.env")
scp -q $O -P "$P" "$W/sphere_check_ar.py" "$B:$H/sphere_check_ar.py"
T=900 xa "cd $H && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 python3 sphere_check_ar.py $H/code_f2c21236 -- $FL 2>&1 | grep -v -i warning" > "$L/sphere_check_$S128.txt" 2>&1
if [ "$(tail -n 1 "$L/sphere_check_$S128.txt")" != PASS ]; then
  ev "SPHERE CHECK FAIL S128 on $LABEL GPU $G: no start ($(tail -n 3 "$L/sphere_check_$S128.txt" | paste -sd'|' | cut -c1-300))"
  exit 2
fi
ev "SPHERE CHECK PASS S128 on $LABEL GPU $G: $(grep -E 'norm|unchanged|finite' "$L/sphere_check_$S128.txt" | sed -E 's/: PASS: /: /' | cut -c1-110 | paste -sd';')"
(cd "$W" && setsid -f nohup bash start_au.sh "$S128" "$G" >> "$L/start_$S128.log" 2>&1 < /dev/null)
log "start_au.sh started (log logs/start_$S128.log)"
sleep 120
(cd "$W" && RUNS="$S128" setsid -f nohup bash watch_au.sh >> "$L/watch_au.log" 2>&1 < /dev/null)
(cd "$W" && setsid -f nohup bash end_copy_au.sh "$S128" >> "$L/end_copy_$S128.log" 2>&1 < /dev/null)
log "watch_au.sh and end_copy_au.sh started; end"
