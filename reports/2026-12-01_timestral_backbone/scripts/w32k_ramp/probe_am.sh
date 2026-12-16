#!/bin/bash
# cf#513, 2026-12-16: check (b) of the orchestrator (about 18:45 UTC): the first steps of each of the 3 commands on its
# trainer GPU of cf-513am (run 1 GPU 0, run 2 GPU 1, run 3 GPU 2), all 3 at one time: the rate near step 300, the rate
# and the GPU use from step ~100 to step 600 (no data wait: the GPU in use near 100 % of the time), the peak memory, and
# the first batch (53 real rows at batch 64, 212 at batch 256). Each probe runs run.sh of the run folder in
# /workspace/cf513/probe_<MODE>/<run>/ (not the run folder), with train_sampler.sh; at 700 rows of the losses CSV (or
# after 25 min) the probe stops the trainer by its PID. MODE=local: the exact FLAGS (the local copy, --data-root).
# MODE=hub: the FLAGS with no "--data-root /workspace/gift" (the Hub stream with the token), for the peak memory and the
# first batch before the end of the local copy.
# TAG (optional): a name for the probe folders (the code of the probe). EXTRA (optional): flags added to the FLAGS before
# --run-name. CODE8 (optional): the code folder code_<CODE8> in place of that of run.env. ROWS (default 700): the rows of the
# losses CSV at the stop (1,100: a save at step 1,000 for first_save_check.py).
#   MODE=<hub|local> [TAG=<name>] bash probe_am.sh > logs/probe_<MODE>[_<TAG>].log 2>&1
set -uo pipefail
MODE="${MODE:?}"; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_ramp; L=$W/logs; H=/workspace/cf513; PR=$H/probe_$MODE${TAG:+_$TAG}
B=root@76.71.90.228; BP=41463
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) probe_$MODE: $*"; }
RUNS=(timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k:0
      timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k:1
      timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k:2)
[ "$MODE" = local ] && { [ -s "$L/READY_cf-513am" ] || { log "ABORT: no READY_cf-513am"; exit 2; }; }
xa "[ ! -e $PR ] && mkdir -p $PR" || { log "ABORT: $PR exists, or no ssh"; exit 2; }
for x in "${RUNS[@]}"; do
  run=${x%:*}; g=${x#*:}; D=$W/probe_$MODE${TAG:+_$TAG}/$run
  mkdir -p "$D"; cp -p "$CF/box_train/$run"/{run.sh,run.env} "$W/train_sampler.sh" "$D/"
  [ "$MODE" = hub ] && sed -i 's# --data-root /workspace/gift##' "$D/run.env"
  [ -n "${EXTRA:-}" ] && sed -i "s# --run-name # $EXTRA --run-name #" "$D/run.env"
  [ -n "${CODE8:-}" ] && sed -i "s#^CODE=/workspace/cf513/code_.*#CODE=/workspace/cf513/code_$CODE8#" "$D/run.env"
  used=$(xa "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || { log "ABORT: GPU $g is not free: $used"; exit 2; }
  timeout 600 rsync -a -e "ssh -p $BP $O" "$D/" "$B:$PR/$run/" < /dev/null || { log "ABORT: rsync $run"; exit 2; }
  xa "cd $PR/$run && mkdir -p logs && grep '^FLAGS' run.env && (CUDA_VISIBLE_DEVICES=$g setsid -f nohup bash run.sh >> logs/train.log 2>&1 < /dev/null) \
      && (setsid -f nohup bash train_sampler.sh $PR/$run $PR/$run/checkpoints/${run}_losses.csv $g ${ROWS:-700} >> logs/train_sampler.log 2>&1 < /dev/null)" \
    | sed "s/^/$(date -u +%FT%TZ) probe_$MODE $run GPU $g: /"
done
end=$(( $(date +%s) + 25 * 60 )); left=3
declare -A DONE=()
while [ "$left" -gt 0 ] && [ "$(date +%s)" -lt "$end" ]; do
  sleep 20
  for x in "${RUNS[@]}"; do
    run=${x%:*}; g=${x#*:}; R=$PR/$run
    [ -n "${DONE[$run]:-}" ] && continue
    n=$(xa "tail -n 1 $R/logs/first_rows.tsv 2> /dev/null | cut -d' ' -f2"); pid=$(xa "cat $R/trainer.pid 2> /dev/null")
    if [ "${n:-0}" -ge "${ROWS:-700}" ] 2> /dev/null || { [ -n "$pid" ] && ! xa "kill -0 $pid" 2> /dev/null; }; then
      [ -n "$pid" ] && xa "kill -TERM $pid 2> /dev/null; sleep 10; kill -0 $pid 2> /dev/null && kill -KILL $pid; true"
      DONE[$run]=1; left=$((left - 1)); log "$run: stopped at ${n:-?} rows of the CSV (PID $pid)"
    fi
  done
done
for x in "${RUNS[@]}"; do
  run=${x%:*}; g=${x#*:}; R=$PR/$run; D=$W/probe_$MODE${TAG:+_$TAG}/$run
  pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -KILL $pid 2> /dev/null; true"
  sleep 5
  scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$D/" 2> /dev/null
  scp -q -P "$BP" $O "$B:$R/checkpoints/${run}_losses.csv" "$D/" 2> /dev/null
  python3 "$W/first_steps.py" "$D/first_rows.tsv" "$D/first_gpu.csv" "$D/first_cpu.tsv" "$D/train.log" > "$D/first_steps.txt" 2>&1
  log "== $run (GPU $g):"; sed "s/^/$(date -u +%FT%TZ) probe_$MODE $run: /" "$D/first_steps.txt"
  grep -h -E "Traceback|Error|error" "$D/train.log" | head -n 3 | sed "s/^/$(date -u +%FT%TZ) probe_$MODE $run: train.log: /"
  log "$run: GPU $g after the probe: $(xa "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader")"
done
log "end"
