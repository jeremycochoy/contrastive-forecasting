#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_red_brief.md, the cf-513an path of the orchestrator of 19:30 UTC): R32 starts on GPU 0 of cf-513an
# right after the trainer of run C. In order:
#   1. wait for the end of the trainer of C (its supervise.log: "stop file, end", or another end), then for a free GPU 0 (no
#      compute process, less than 1,000 MiB, at 2 checks 30 s apart);
#   2. the 3 GPU test files of c74fa6a4 on GPU 0 (gpu_tests_box.sh with the code c74fa6a4; GPU 1 holds the heads of C, about
#      29 GB of 32 GB): about 2 min, the event GPU TESTS;
#   3. start_an.sh <R32> 0 (the checks, the puller, the first steps, the 1k check).
#   setsid -f nohup bash start_r32_after_c.sh >> logs/start_r32_after_c.log 2>&1 < /dev/null
set -uo pipefail
W=/home/jupyter/cf_runs/cf-513/w32k_p16; L=$W/logs; H=/workspace/cf513
RC=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
R32=timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@154.7.90.1; P=46047; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p $P $B "$@"; }
log() { echo "$(date -u +%FT%TZ) start_r32_after_c: $*"; }
free() { local u; u=$(x "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' '); [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ]; }
log "wait for the end of the trainer of C"
until [ "$(x "grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $H/$RC/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 30; done
log "the trainer of C ended: $(x "tail -n 2 $H/$RC/logs/supervise.log" | paste -sd'|')"
until free && sleep 30 && free; do sleep 30; done
log "GPU 0 is free: the GPU tests of c74fa6a4 on GPU 0"
sed -e 's#^V=/workspace/test_venv; C=/workspace/cf513/code_8090b8a0#V=/workspace/test_venv; C=/workspace/cf513/code_c74fa6a4#' "$W/gpu_tests_box.sh" > "$W/gpu_tests_box_c74fa6a4.sh"
scp -q $O -P $P "$W/gpu_tests_box_c74fa6a4.sh" $B:/workspace/gpu_tests_box_c74fa6a4.sh
T=900 x "cd /workspace && CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box_c74fa6a4.sh > /workspace/logs/gpu_tests_c74fa6a4.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_c74fa6a4.log "$L/gpu_tests_c74fa6a4_cf-513an.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_c74fa6a4_cf-513an.log" | sed -E 's/, [0-9]+ warnings? in .*//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS c74fa6a4 on cf-513an GPU 0 (before the start of R32): $counts" >> "$L/events.log"
log "GPU tests: $counts"
until free; do sleep 10; done
log "start_an.sh $R32 0"
cd "$W" && bash start_an.sh "$R32" 0 >> "$L/start_$R32.log" 2>&1
log "start_an.sh: $(tail -n 1 "$L/start_$R32.log" | cut -c1-200)"
