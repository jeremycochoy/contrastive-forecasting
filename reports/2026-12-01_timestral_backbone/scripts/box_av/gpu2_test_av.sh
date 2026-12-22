#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 12:35 UTC, for the machine choice of the user): "Run the trainer of [E+Lrep]
# (code f2c21236, its FLAGS from the cf-513as run.env, --data-root /workspace/gift if the copy is READY, else wait for READY) with a
# throwaway run name and no saves (--save-every 1000000, no S3). Test 3 cases: 1 trainer alone, then 2 at once, then 3 at once, all on
# GPU 2. Let each case run 600 steps after the compile. For each trainer give steps/s, the data wait and the peak memory, and give the
# sum of steps/s of each case. Delete the throwaway files after. [...] If the [F] save of 10k comes first, the [F] head has priority:
# stop the test." In order: READY; logs/HOLD_gpu2 (the dispatcher gives GPU 2 no job during the test); the 3 cases (gpu2test/
# gpu2_case.sh on the box, timed_train.py: the rate and the data wait from step 100 to step 700); a watcher writes the file STOP of
# the test folder on the box at the first 10k save of [F] or [F+Lrep]; after each case the results to logs/gpu2test/ and the table
# (analyse.py); at the end the throwaway folder /workspace/gpu2test goes, HOLD_gpu2 goes, and an event line GPU2 TEST.
#   setsid -f nohup bash gpu2_test_av.sh >> logs/gpu2_test_av.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; T=/workspace/gpu2test; B=root@70.78.140.110; P=37502
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${TO:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) gpu2_test: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
ten() { xa "ls $H/$R0/checkpoints/ $H/$R1/checkpoints/ 2> /dev/null" | grep -q -E "_10k_optimizer\.pth$"; }
log "start: wait for READY_cf-513av"
until [ -s "$L/READY_cf-513av" ]; do grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { log "COPY CHECK FAIL: no test"; exit 2; }; sleep 15; done
ten && { ev "GPU2 TEST NOT RUN: a 10k save of [F] exists before READY (the [F] head has priority)"; exit 0; }
echo "$(date -u +%FT%TZ) the GPU 2 test of the orchestrator (gpu2_test_av.sh): no job of the dispatcher on GPU 2" > "$L/HOLD_gpu2"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$EL/run.env")
grep -q -- "--data-root /workspace/gift" <<< "$FL" || { log "the FLAGS of [E+Lrep] have no --data-root"; rm -f "$L/HOLD_gpu2"; exit 2; }
FL="${FL% --run-name *}"   # the run name of each trainer is a throwaway name
xa "mkdir -p $T && rm -f $T/STOP" && scp -q -P "$P" $O "$W/gpu2test/timed_train.py" "$W/gpu2test/gpu2_case.sh" "$B:$T/" || { log "no copy"; rm -f "$L/HOLD_gpu2"; exit 2; }
used=$(xa "nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || { log "GPU 2 is not free: $used"; rm -f "$L/HOLD_gpu2"; exit 2; }
( while sleep 20; do [ -e "$L/gpu2_test_done" ] && exit 0; if ten; then xa "touch $T/STOP"; echo "$(date -u +%FT%TZ) gpu2_test: a 10k save of [F] or [F+Lrep]: STOP"; exit 0; fi; done ) &
watcher=$!
log "the FLAGS (with a throwaway run name and --save-every 1000000 for each trainer): $FL"
mkdir -p "$L/gpu2test"; sums=""
for n in 1 2 3; do
  xa "[ -e $T/STOP ]" && { log "STOP before case $n"; break; }
  max=$(( 600 + 300 * n ))
  log "case $n: $n trainers on GPU 2 (at most $max s)"
  TO=$(( max + 300 )) xa "cd $T && bash gpu2_case.sh $n $max -- $FL" > "$L/gpu2test/case${n}_run.log" 2>&1
  timeout 300 rsync -a --exclude='throwaway_*' -e "ssh -p $P $O" "$B:$T/case$n/" "$L/gpu2test/case$n/" < /dev/null
  python3 "$W/gpu2test/analyse.py" "$L/gpu2test/case$n" > "$L/gpu2test/case${n}.txt" 2>&1
  cat "$L/gpu2test/case${n}.txt" | sed "s/^/$(date -u +%FT%TZ) gpu2_test: /"
  s=$(grep -o -E "the sum of the rates [0-9.]+ steps/s" "$L/gpu2test/case${n}.txt" | awk '{print $5}')
  sums="$sums case $n: ${s:-n/a} steps/s;"
  ls "$L/gpu2test/case$n"/timing_t*.txt > /dev/null 2>&1 || break
done
touch "$L/gpu2_test_done"; kill "$watcher" 2> /dev/null
left=$(xa "rm -rf $T; ls -d $T 2> /dev/null | wc -l; nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
log "the throwaway folder $T deleted on the box (left: ${left% *}); processes on GPU 2: ${left#* }"
rm -f "$L/HOLD_gpu2"
ev "GPU2 TEST END ([E+Lrep] trainers on GPU 2, 600 steps after the compile, the local copy):$sums $(paste -sd' ' "$L"/gpu2test/case?.txt | cut -c1-600)"
log "end"
