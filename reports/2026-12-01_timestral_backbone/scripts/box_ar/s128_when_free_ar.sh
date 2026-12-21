#!/bin/bash
# cf#513, 2026-12-21 (the order of the orchestrator, about 18:1x UTC): [S128] trains alone on GPU 2 of cf-513ar when the 80k head of
# [C] + L_rep and its 3 scores end there. In order:
#   1. wait until the dispatcher started the 3 scores of the 80k stop of [C] + L_rep (its log: "GPU <g>: score C+L_rep 80k <label>");
#   2. write logs/HOLD_gpu2 (jobs_ar_v9.sh starts no new job on GPU 2); wait until GPU 2 holds no process (2 checks, 60 s apart);
#   3. sphere_check_ar.py on GPU 2 with the FLAGS of S128 (the norms at sqrt(128) = 11.31, e and the query tokens unchanged, a
#      finite first step). At a FAIL: an event line, no start;
#   4. start_ar.sh <S128> 2 (the first 600 steps: the rate, the data wait, the peak; the 1k check);
#   5. at the end of S128 (supervise.sh: stop file, end): remove logs/HOLD_gpu2, so GPU 2 takes heads again.
#   setsid -f nohup bash s128_when_free_ar.sh >> logs/s128_when_free_ar.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs; H=/workspace/cf513
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; G=2
B=root@151.237.25.16; P=24216
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) s128_when_free: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for the 3 scores of the 80k stop of C+L_rep"
until [ "$(grep -c -E 'GPU [0-9]: score C\+L_rep 80k ts(_c8192|_c1024)? \(score code' "$L/jobs_ar.log")" -ge 3 ]; do sleep 60; done
touch "$L/HOLD_gpu$G"
ev "GPU $G HELD FOR S128: the 3 scores of the 80k stop of C+L_rep started ($(grep -E 'GPU [0-9]: score C\+L_rep 80k' "$L/jobs_ar.log" | sed -E 's/^([^ ]+) .*(GPU [0-9]: score C\+L_rep 80k [a-z0-9_]+).*/\2 at \1/' | paste -sd';'))"
free=0
while [ "$free" -lt 2 ]; do
  n=$(xa "nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l; nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits" | paste -sd' ')
  if [ "${n%% *}" = 0 ] && [ "${n##* }" -lt 1000 ] 2> /dev/null; then free=$((free + 1)); else free=0; fi
  sleep 60
done
log "GPU $G holds no process"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$S128/run.env")
scp -q $O -P "$P" "$W/sphere_check_ar.py" "$B:$H/sphere_check_ar.py"
T=900 xa "cd $H && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 python3 sphere_check_ar.py $H/code_f2c21236 -- $FL 2>&1 | grep -v -i warning" > "$L/sphere_check_$S128.txt" 2>&1
if [ "$(tail -n 1 "$L/sphere_check_$S128.txt")" != PASS ]; then
  ev "SPHERE CHECK FAIL S128 on GPU $G: no start ($(tail -n 3 "$L/sphere_check_$S128.txt" | paste -sd'|' | cut -c1-300))"
  exit 2
fi
ev "SPHERE CHECK PASS S128 on GPU $G: $(grep -E 'norm|unchanged|finite' "$L/sphere_check_$S128.txt" | sed -E 's/: PASS: /: /' | cut -c1-110 | paste -sd';')"
bash "$W/start_ar.sh" "$S128" "$G" >> "$L/start_$S128.log" 2>&1
log "start_ar.sh ended: $(tail -n 1 "$L/start_$S128.log" | cut -c1-200)"
until [ "$(xa "grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $H/$S128/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 300; done
rm -f "$L/HOLD_gpu$G"
ev "GPU $G FREE AGAIN: S128 ended ($(xa "tail -n 2 $H/$S128/logs/supervise.log" | paste -sd'|' | cut -c1-200)); logs/HOLD_gpu$G removed"
