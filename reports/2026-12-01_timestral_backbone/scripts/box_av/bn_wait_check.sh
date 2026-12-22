#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 12:25 UTC): "For [BN]: stay on f2c21236, but if its data wait stays above
# 20 % after the copy, resume it at its next save with --data-root /workspace/gift." In order:
#   1. wait for READY_cf-513av (the end and the check of the copy) and for the RESUME START events of [F] and [F+Lrep] (their resumes
#      leave the Hub stream when the copy is READY), or 90 min;
#   2. 10 min of samples of GPU 3 (nvidia-smi each second, logs/bn_wait_gpu3.csv), no head on GPU 3 (logs/HOLD_gpu3): the data wait
#      = 100 % minus the mean GPU use; the rate of [BN] from 2 log lines of its train.log, 10 min apart;
#   3. data wait above 20 %: the event BN DATA WAIT and switch_av.sh for [BN] with DATA=local and the code f2c21236 (its next save);
#      else the event BN DATA WAIT with "no resume".
#   setsid -f nohup bash bn_wait_check.sh >> logs/bn_wait_check.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; B=root@70.78.140.110; P=37502
BN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) bn_wait_check: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for READY_cf-513av and the 2 RESUME START events (or 90 min after READY)"
until [ -s "$L/READY_cf-513av" ]; do grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { log "COPY CHECK FAIL: end"; exit 2; }; sleep 30; done
end=$(( $(date +%s) + 90 * 60 ))
until grep -q "RESUME START \[F\] " "$L/events.log" && grep -q "RESUME START \[F+Lrep\] " "$L/events.log"; do
  [ "$(date +%s)" -lt "$end" ] || { log "no 2 RESUME START events after 90 min: measure now"; break; }
  sleep 30
done
step() { xa "grep -E '^\[ *[0-9]+\]' $H/$BN/logs/train.log | tail -n 1" | sed -E 's/^\[ *([0-9]+)\].*/\1/'; }
s0=$(step); t0=$(date +%s)
log "the samples of GPU 3 for 10 min from step $s0 of [BN]"
T=700 xa "timeout 600 nvidia-smi -i 3 --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1" > "$L/bn_wait_gpu3.csv" 2> /dev/null
s1=$(step); t1=$(date +%s)
use=$(awk -F', ' 'NF >= 3 {s += $2; n++} END {if (n) printf "%.1f", s / n}' "$L/bn_wait_gpu3.csv")
n=$(grep -c ', ' "$L/bn_wait_gpu3.csv")
rate=$(python3 -c "print(f'{($s1 - $s0) / ($t1 - $t0):.2f}')" 2> /dev/null)
wait=$(python3 -c "print(f'{100 - $use:.0f}')")
log "GPU 3: mean use $use % ($n samples); the data wait about $wait %; [BN] steps $s0 to $s1: about $rate steps/s (log lines)"
if python3 -c "import sys; sys.exit(0 if 100 - $use > 20 else 1)"; then
  ev "BN DATA WAIT about $wait % after the copy (GPU 3 mean use $use %, $n samples in 10 min; $rate steps/s): above 20 %: the resume of [BN] at its next save with --data-root /workspace/gift (switch_av.sh, code f2c21236)"
  DATA=local setsid -f nohup bash "$W/switch_av.sh" "$BN" 3 "[BN]" f2c21236 >> "$L/switch_$BN.log" 2>&1 < /dev/null
  log "switch_av.sh started for [BN]"
else
  ev "BN DATA WAIT about $wait % after the copy (GPU 3 mean use $use %, $n samples in 10 min; $rate steps/s): 20 % or less: no resume, [BN] stays on the Hub stream"
fi
log "end"
