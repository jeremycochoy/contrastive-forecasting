#!/bin/bash
# cf#528 4 runs: steps 7 and 8 of start4.sh only (start4.sh ended with ABORT at step 7, 15:41 UTC: the first trainer of 3Sphere
# stopped at step 50,001 before the check: the shared torch.compile cache, RUNNER_NOTES.md). The text of start4.sh:
#   1. The local copy: the line "end: rc 0" of /workspace/logs/copy_gift.log and of its 2 parts, then check_local_copy.py
#      --sha256 of cf#513 (reports/2026-12-01_timestral_backbone/scripts/box/check_local_copy.py), with no token, against the
#      index of the code: PASS (logs/check_local_copy.log).
#   2. The codes: the md5 of the trees /workspace/code_33e5df3d and /workspace/code_4f5f4dc7 = the elisa copies.
#   3. The GPU tests (gpu_tests4.sh): each test file ends with rc 0 on each GPU. For 33e5df3d, one failed test of
#      test_sigreg_residual.py passes only when it is the known flaky test of run 3b (runner3b/RUNNER_NOTES.md: its projections
#      have no seed; 29 of 200 seeds fail; the Orchestrator: do not stop).
#   4. The run folders box_run4/<run> to the box (3sphere and the 3Clean folder to /workspace/cf528/, lrep and mup to
#      /workspace/cf513/): the md5 of each tree on both sides. 3sphere holds the 50k pair of run 3b in checkpoints/.
#   5. The 4 GPUs are free (less than 1,000 MiB used, no process).
#   6. jobs4.py, jobs4.json and the file HOLD (3Clean can come) to /workspace/runner4; jobs4.py starts; the file go of the 3 run
#      folders: jobs4.py starts the trainer of each on its GPU (3sphere 0, lrep 1, mup 2) at its next minute.
#   7. Each trainer: its PID, its environment (CUDA_VISIBLE_DEVICES of its GPU, HF_HUB_OFFLINE=1, the allocator, 4 threads),
#      nvidia-smi lists it on its GPU, and its first lines (logs/start_checks_<tag>.txt).
#   8. The elisa pullers pull4.sh 3sphere, lrep and mup.
#   bash start4.sh >> logs/start4.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=root@76.71.90.228; P=40325; WT=/tmp/contrastive-forecasting-528
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
LREP=timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
MUP=timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k
declare -A BOXDIR=([3sphere]=/workspace/cf528/$R3B [lrep]=/workspace/cf513/$LREP [mup]=/workspace/cf513/$MUP)
declare -A RUNOF=([3sphere]=$R3B [lrep]=$LREP [mup]=$MUP)
declare -A GPUOF=([3sphere]=0 [lrep]=1 [mup]=2)
declare -A CODEMD5=([33e5df3d]=4045c5bf525f603d15093bdd087b6c3a [4f5f4dc7]=cce912e983b5cb5923f7f692e939450a)
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) start4: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
L=$W/logs; mkdir -p "$L"
# 7. the trainers
for t in 3sphere lrep mup; do
  H=${BOXDIR[$t]}; g=${GPUOF[$t]}; RUN=${RUNOF[$t]}
  pid=""; for i in $(seq 1 40); do pid=$(xb "cat $H/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xb "kill -0 $pid" && break; pid=""; sleep 15; done
  [ -n "$pid" ] || fail "$t: no trainer PID"
  for i in $(seq 1 60); do xb "grep -q -E '^\[ *[0-9]+\] loss=' $H/logs/train.log" && break; xb "kill -0 $pid" || break; sleep 15; done
  envl=$(xb "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' | sed -E 's/^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.*/\1=(set)/' | LC_ALL=C sort | paste -sd' '; nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep -c '^$pid,'; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'")
  want="CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  log "7. $t: the trainer PID $pid: $(head -n 1 <<< "$envl"); listed by nvidia-smi: $(sed -n 2p <<< "$envl"), on GPU $g: $(sed -n 3p <<< "$envl")"
  [ "$(head -n 1 <<< "$envl")" = "$want" ] || fail "$t: the environment of the trainer: '$(head -n 1 <<< "$envl")', not '$want'"
  [ "$(sed -n 3p <<< "$envl")" = 1 ] || fail "$t: nvidia-smi does not list the trainer $pid on GPU $g"
  C=$L/start_checks_$t.txt
  xb "grep -m 1 'run.sh: python3' $H/logs/train.log; grep -m 1 -E '^resumed ' $H/logs/train.log; grep -m 1 'the GPU generator' $H/logs/train.log; grep -m 1 ' parameters, ' $H/logs/train.log; grep -m 1 '^first batch' $H/logs/train.log; grep -m 2 -E '^\[ *[0-9]+\] loss=' $H/logs/train.log; nvidia-smi -i $g --query-gpu=memory.used,utilization.gpu --format=csv,noheader" > "$C"
  log "7. $t: the first lines: $(paste -sd'|' "$C" | cut -c1-1200)"
  ev "TRAINER START ($t) on cf-528e GPU $g: PID $pid; $(grep -m 1 ' parameters, ' "$C" | cut -c1-140); $(grep -m 1 -E '^\[ *[0-9]+\] loss=' "$C" | cut -c1-140)"
done
# 8. the pullers
for t in 3sphere lrep mup; do (cd "$W" && setsid -f nohup bash pull4.sh "$t" >> "$L/pull_$t.log" 2>&1 < /dev/null); done
log "8. the elisa pullers pull4.sh 3sphere, lrep and mup (logs/pull_<tag>.log)"
log "end"
