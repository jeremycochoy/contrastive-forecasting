#!/bin/bash
# cf#528 4 runs (run_brief_4runs.md): the start of the 3 trainers on cf-528e, from elisa (start_box.sh of runs 3b and 3c,
# scripts/runner3c/). Each step must pass; a failure prints ABORT and ends.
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
# 1. the local copy
log "1. wait for the end of the copy"
end=$(( $(date +%s) + 4 * 3600 ))
CL="/workspace/logs/copy_gift.log /workspace/logs/copy_gift_part_a.log /workspace/logs/copy_gift_part_b.log"
until xb "for f in $CL; do grep -q -E 'copy( part_[ab])?: end: rc 0' \$f || exit 1; done"; do
  xb "grep -q -E 'copy( part_[ab])?: end: rc [1-9]' $CL" && fail "the copy ended with an error: $(xb "grep -h -E ': end: rc' $CL" | paste -sd'|')"
  [ "$(date +%s)" -lt "$end" ] || fail "no end of the copy after 4 h"
  sleep 60
done
log "the copy: $(xb "grep -h -E ': end: rc 0' $CL" | paste -sd'|')"
if ! grep -q -x 'local copy: PASS' "$L/check_local_copy.log" 2> /dev/null; then
  scp -q -P "$P" $O "$WT/reports/2026-12-01_timestral_backbone/scripts/box/check_local_copy.py" "$B:/workspace/check_local_copy.py" || fail "no copy of check_local_copy.py"
  xb "cd /workspace && rm -f logs/check_local_copy.log && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/workspace/hf_home_check OMP_NUM_THREADS=1 setsid -f nohup bash -c 'python3 check_local_copy.py /workspace/gift /workspace/code_33e5df3d/gift_pretrain_index.json.gz --sha256 --workers 24; echo rc \$?' > logs/check_local_copy.log 2>&1 < /dev/null" || fail "no start of check_local_copy.py"
  log "1. check_local_copy.py --sha256 (24 workers, no token) runs on the box"
  end=$(( $(date +%s) + 2 * 3600 ))
  until xb "grep -q -E '^rc [0-9]+$' /workspace/logs/check_local_copy.log"; do
    [ "$(date +%s)" -lt "$end" ] || fail "check_local_copy.py: no end after 2 h"; sleep 30
  done
  scp -q -P "$P" $O "$B:/workspace/logs/check_local_copy.log" "$L/check_local_copy.log"
  sed "s/^/$(date -u +%FT%TZ) check_local_copy: /" "$L/check_local_copy.log"
  grep -q -x 'local copy: PASS' "$L/check_local_copy.log" || fail "check_local_copy.py: no PASS ($(tail -n 2 "$L/check_local_copy.log" | paste -sd'|'))"
fi
ev "COPY CHECK PASS: $(grep -E '^(1|2|3)\. ' "$L/check_local_copy.log" | cut -c1-120 | paste -sd';')"
# 2. the codes
for s in 33e5df3d 4f5f4dc7; do
  b=$(xb "cd /workspace/code_$s && $SUMS"); [ "$b" = "${CODEMD5[$s]}" ] || fail "/workspace/code_$s md5 $b, not ${CODEMD5[$s]}"
  log "2. /workspace/code_$s md5 $b = the elisa copy"
done
# 3. the GPU tests
until [ "$(xb "pgrep -c -f 'gpu_tests4[.]sh'")" = 0 ]; do log "3. the GPU tests run: wait"; sleep 30; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
FLAKY=test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances
for f in "$L"/gpu_tests/gpu_tests_*.log; do
  n=$(grep -c -E 'end tests/[a-z_]+\.py: rc' "$f"); bad=$(grep -E 'end tests/[a-z_]+\.py: rc [1-9]' "$f" | sed -E 's/.*end (tests[^:]+): rc.*/\1/')
  sums=$(grep -E '^[0-9]+ (passed|failed)|^=+ .*(passed|failed)|^FAILED' "$f" | paste -sd'|')
  log "3. $(basename "$f"): $n files ended; $sums"
  for t in $bad; do
    fails=$(grep -E '^FAILED ' "$f" | grep -F "$t" | sed -E 's/^FAILED [^:]+::([A-Za-z0-9_]+).*/\1/' | sort -u)
    if [ "$t" = tests/test_sigreg_residual.py ] && [ "$fails" = "$FLAKY" ] && [[ "$f" == *33e5df3d* ]]; then
      ev "GPU TEST NOTE: $(basename "$f"): only the known flaky test $FLAKY failed (run 3b: no seed of its projections)"
    else
      fail "GPU tests: $(basename "$f"): $t rc not 0 (failed: $(paste -sd' ' <<< "$fails"))"
    fi
  done
done
for g in 0 1 2 3; do ls "$L"/gpu_tests/gpu_tests_*_gpu$g.log > /dev/null 2>&1 || fail "no GPU test log of GPU $g"; done
ev "GPU TESTS: each file rc 0 on each GPU (33e5df3d: test_kernels, test_sigreg_residual on GPUs 0 and 3; 4f5f4dc7: test_kernels on GPUs 1, 2 and 3)"
# 4. the run folders
for t in 3sphere lrep mup; do
  H=${BOXDIR[$t]}; S=$W/../box_run4/${RUNOF[$t]}
  xb "[ ! -e $H ]" || fail "$H exists on the box"
  xb "mkdir -p $(dirname "$H")" && timeout 600 rsync -a -e "ssh -p $P $O" "$S/" "$B:$H/" < /dev/null || fail "rsync of the run folder $t"
  a=$(cd "$S" && bash -c "$SUMS"); b=$(xb "cd $H && $SUMS")
  [ -n "$b" ] && [ "$a" = "$b" ] || fail "$H md5 elisa $a, box $b"
  log "4. $t: $H md5 $a on both sides"
done
log "4. 3sphere checkpoints/ on the box: $(xb "cd ${BOXDIR[3sphere]}/checkpoints && md5sum * | cut -c1-32,34- | sed 's/  / /'" | paste -sd'|')"
# 5. the GPUs
for g in 0 1 2 3; do
  u=$(xb "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $g is not free: $u (MiB used, processes)"
done
log "5. the 4 GPUs are free"
# 6. the queue and the go of the 3 trainers
xb "[ ! -e /workspace/runner4/jobs4.log ]" || fail "jobs4.log exists on the box: jobs4.py ran before"
scp -q -P "$P" $O "$W/jobs4.py" "$W/jobs4.json" "$B:/workspace/runner4/" || fail "no copy of jobs4.py"
xb "cd /workspace/runner4 && touch HOLD && setsid -f nohup python3 jobs4.py >> jobs4.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs4[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs4.py on the box"
log "6. jobs4.py pid $jp: $(xb "head -n 1 /workspace/runner4/jobs4.log")"
for t in 3sphere lrep mup; do xb "date -u +%FT%TZ > ${BOXDIR[$t]}/go"; done
ev "GO of the 3 trainers (the files go): jobs4.py starts them at its next minute"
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
