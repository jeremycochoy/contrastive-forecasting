#!/bin/bash
# cf#528 4 runs: the start of the 7 cf#513 heads on cf-528f (the go of the cf#528 orchestrator, 18:5x UTC: "Run there the 7 cf#513
# heads in the order of the stops: mup 10k, lrep 20k, mup 20k, lrep 40k, mup 40k, then lrep 80k and mup 80k ... Give each head
# its 3 scores at once"). start4.sh of cf-528e with no trainer. Each step must pass; a failure prints ABORT and ends.
#   0. setup_box4.sh of cf-528f has ended (gcc, the GIFT-Eval data, the packages, the code 4f5f4dc7 with the md5 of its tree).
#   1. The GPU tests of 4f5f4dc7 (tests/test_kernels.py, gpu_tests4.sh) on the 4 GPUs during the copy, each with a compile cache of
#      its own; then the copy (3 end lines rc 0) and check_local_copy.py --sha256 (PASS); then each test file rc 0.
#   2. The GIFT-Eval data in RAM (/dev/shm/gift-eval-data, the md5 of the tree = /workspace/gift-eval-data; the run.env of lrep
#      reads it there, as on cf-528e).
#   3. The run folders box_run4f/<run> (run.env, score.env and the scripts of cf-528e; the saves of the stops; logs/trainer.end:
#      no trainer here) to /workspace/cf513/<run>: the md5 of each tree on both sides.
#   4. The 4 GPUs are free. jobs4.py with jobs4f.json (as jobs4.json on the box; no file HOLD, no file go).
#   5. The elisa pullers: pull4.sh lrep and mup with PULL_D=/home/jupyter/cf_runs/cf-513/box_cf-528f/<run> and RESULTS_BOX=<the
#      results_box/ of the run>.
#   bash start4f.sh >> logs/cf-528f/start4f.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=root@82.141.118.45; P=17363; WT=/tmp/contrastive-forecasting-528; NAME=cf-528f
LREP=timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
MUP=timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k
CODE=/workspace/code_4f5f4dc7; CODE_MD5=cce912e983b5cb5923f7f692e939450a
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
L=$W/logs/$NAME; mkdir -p "$L"
log() { echo "$(date -u +%FT%TZ) start4f: $*"; }
ev() { echo "$(date -u +%FT%TZ) $NAME $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
# 0. the base
until grep -q 'setup_box4: end$' "$L/setup_box4.log" 2> /dev/null; do
  grep -q 'ABORT' "$L/setup_box4.log" 2> /dev/null && fail "setup_box4.sh: $(grep ABORT "$L/setup_box4.log" | tail -n 1)"
  sleep 20
done
grep -q 'GIFT-Eval data md5 match' "$L/setup_box4.log" || fail "setup_box4.sh: no GIFT-Eval md5 match"
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "0. the base: $(grep -E 'md5 match|imports rc' "$L/setup_box4.log" | cut -c1-160 | paste -sd'|'); $CODE md5 $b"
# 1. the GPU tests during the copy, then the copy check
for g in 0 1 2 3; do
  xb "cd /workspace/runner4 && (C=$CODE CUDA_VISIBLE_DEVICES=$g TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/tests_gpu$g setsid -f nohup bash gpu_tests4.sh tests/test_kernels.py > /workspace/logs/gpu_tests_4f5f4dc7_gpu$g.log 2>&1 < /dev/null)"
done
log "1. the GPU tests of 4f5f4dc7 run on the 4 GPUs"
end=$(( $(date +%s) + 4 * 3600 ))
CL="/workspace/logs/copy_gift.log /workspace/logs/copy_gift_part_a.log /workspace/logs/copy_gift_part_b.log"
until xb "for f in $CL; do grep -q -E 'copy( part_[ab])?: end: rc 0' \$f || exit 1; done"; do
  xb "grep -q -E 'copy( part_[ab])?: end: rc [1-9]' $CL" && fail "the copy ended with an error: $(xb "grep -h -E ': end: rc' $CL" | paste -sd'|')"
  [ "$(date +%s)" -lt "$end" ] || fail "no end of the copy after 4 h"
  sleep 60
done
log "1. the copy: $(xb "grep -h -E ': end: rc 0' $CL" | paste -sd'|')"
scp -q -P "$P" $O "$WT/reports/2026-12-01_timestral_backbone/scripts/box/check_local_copy.py" "$B:/workspace/check_local_copy.py" || fail "no copy of check_local_copy.py"
xb "cd /workspace && rm -f logs/check_local_copy.log && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/workspace/hf_home_check OMP_NUM_THREADS=1 setsid -f nohup bash -c 'python3 check_local_copy.py /workspace/gift $CODE/gift_pretrain_index.json.gz --sha256 --workers 32; echo rc \$?' > logs/check_local_copy.log 2>&1 < /dev/null" || fail "no start of check_local_copy.py"
end=$(( $(date +%s) + 2 * 3600 ))
until xb "grep -q -E '^rc [0-9]+$' /workspace/logs/check_local_copy.log"; do [ "$(date +%s)" -lt "$end" ] || fail "check_local_copy.py: no end after 2 h"; sleep 30; done
scp -q -P "$P" $O "$B:/workspace/logs/check_local_copy.log" "$L/check_local_copy.log"
grep -q -x 'local copy: PASS' "$L/check_local_copy.log" || fail "check_local_copy.py: no PASS ($(tail -n 2 "$L/check_local_copy.log" | paste -sd'|'))"
ev "COPY CHECK PASS: $(grep -E '^(1|2|3)\. ' "$L/check_local_copy.log" | cut -c1-120 | paste -sd';')"
until [ "$(xb "pgrep -c -f 'gpu_tests4[.]sh'")" = 0 ]; do sleep 20; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
for g in 0 1 2 3; do
  f=$L/gpu_tests/gpu_tests_4f5f4dc7_gpu$g.log
  grep -q -E 'end tests/test_kernels\.py: rc 0' "$f" || fail "GPU tests: GPU $g: $(grep -E 'passed|failed|end tests' "$f" | paste -sd'|')"
  log "1. GPU $g: $(grep -E '^[0-9]+ (passed|failed)' "$f" | paste -sd'|')"
done
ev "GPU TESTS: 4f5f4dc7 test_kernels rc 0 on the 4 GPUs"
# 2. the GIFT-Eval data in RAM
r=$(xb "SUMS='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'; rm -rf /dev/shm/gift-eval-data.tmp; cp -a /workspace/gift-eval-data /dev/shm/gift-eval-data.tmp && a=\$(cd /workspace/gift-eval-data && bash -c \"\$SUMS\") && b=\$(cd /dev/shm/gift-eval-data.tmp && bash -c \"\$SUMS\") && [ \"\$a\" = \"\$b\" ] && mv /dev/shm/gift-eval-data.tmp /dev/shm/gift-eval-data && echo \"\$b\"")
[ "$r" = 17fcc7a62603f1e055467a83ac39e591 ] || fail "the GIFT-Eval data in /dev/shm: md5 '$r'"
log "2. /dev/shm/gift-eval-data: md5 of the tree $r (= cf-528e)"
# 3. the run folders
for R in $LREP $MUP; do
  H=/workspace/cf513/$R; S=$W/../box_run4f/$R
  xb "[ ! -e $H ]" || fail "$H exists on the box"
  xb "mkdir -p /workspace/cf513" && timeout 600 rsync -a -e "ssh -p $P $O" "$S/" "$B:$H/" < /dev/null || fail "rsync of $R"
  a=$(cd "$S" && bash -c "$SUMS"); b=$(xb "cd $H && $SUMS")
  [ -n "$b" ] && [ "$a" = "$b" ] || fail "$H md5 elisa $a, box $b"
  log "3. $H md5 $a on both sides"
done
# 4. the GPUs and the queue
for g in 0 1 2 3; do
  u=$(xb "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $g is not free: $u"
done
xb "[ ! -e /workspace/runner4/jobs4.log ]" || fail "jobs4.log exists on the box"
scp -q -P "$P" $O "$W/jobs4.py" "$B:/workspace/runner4/jobs4.py" && scp -q -P "$P" $O "$W/jobs4f.json" "$B:/workspace/runner4/jobs4.json" || fail "no copy of jobs4.py"
xb "cd /workspace/runner4 && rm -f HOLD && setsid -f nohup python3 jobs4.py >> jobs4.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs4[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs4.py on the box"
ev "QUEUE START on $NAME: jobs4.py pid $jp, the 7 heads in the order of the brief"
# 5. the pullers
for t in lrep mup; do
  R=$LREP; [ "$t" = mup ] && R=$MUP
  mkdir -p /home/jupyter/cf_runs/cf-513/box_cf-528f
  (cd "$W" && BOX=$B BOX_PORT=$P PULL_D=/home/jupyter/cf_runs/cf-513/box_cf-528f/$R RESULTS_BOX=/home/jupyter/cf_runs/cf-513/$R/results_box \
     setsid -f nohup bash pull4.sh "$t" >> "$L/pull_$t.log" 2>&1 < /dev/null)
done
log "5. the pullers (logs/$NAME/pull_<tag>.log)"
log "end"
