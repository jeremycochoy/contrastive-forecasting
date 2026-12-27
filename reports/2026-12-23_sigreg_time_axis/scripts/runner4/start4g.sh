#!/bin/bash
# cf#528 3Clean (run 3d) on cf-528g (the go of the cf#528 orchestrator, 19:2x UTC: code 6ca9d28a, FLAGS run3clean.env of 6ca9d28a;
# the GPU tests of test_kernels, test_sigreg_residual and test_sigreg_f; the stops 10k, 20k, 40k, 60k and 80k, each with its head and
# 3 scores at once; the 1k and 5k saves to elisa at once). start4f.sh of cf-528f with the trainer of start4.sh. GPU 0: the trainer;
# GPU 1 (96 GB): 3 slots of jobs4.py (heads and scores at once). Each step must pass; a failure prints ABORT and ends.
#   0. setup_box4.sh of cf-528g has ended (the base with cdbf3977, then SKIP_BASE=1 with 6ca9d28a: the md5 of its tree).
#   1. The GPU tests of 6ca9d28a (started by hand on GPUs 0 and 1, 19:2x UTC, each with a compile cache of its own): each test file
#      rc 0; the copy (3 end lines rc 0) and check_local_copy.py --sha256 (PASS).
#   2. (no RAM copy of the GIFT-Eval data: the disk of cf-528g is fast, and the run.env of 3Clean reads /workspace/gift-eval-data)
#   3. The run folder box_run4g/<run> (make_run4.sh 3clean 6ca9d28a) to /workspace/cf528/<run>: the md5 of the tree on both sides.
#   4. The 2 GPUs are free. jobs4.py with jobs4g.json (as jobs4.json on the box; no file HOLD), then the file go: the trainer.
#   5. The trainer: its PID, its environment, nvidia-smi lists it on GPU 0, its first lines; the losses CSV has sigreg_f_t and
#      sigreg_f_batch, and its first rows are finite.
#   6. The elisa puller: pull4.sh 3clean (RUN3CLEAN=<run>, BOX of cf-528g): each save to elisa and S3 (the 1k and 5k saves too).
#   bash start4g.sh >> logs/cf-528g/start4g.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=root@154.59.156.9; P=28988; WT=/tmp/contrastive-forecasting-528; NAME=cf-528g
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k
CODE=/workspace/code_0ba21599; CODE_MD5=b0c31720abd543c06440ab078279edd9   # = the tree of 6ca9d28a (the GPU tests ran there): 0ba21599 changes only run3clean.env
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
L=$W/logs/$NAME; mkdir -p "$L"
log() { echo "$(date -u +%FT%TZ) start4g: $*"; }
ev() { echo "$(date -u +%FT%TZ) $NAME $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
# 0. the base
until grep -q 'code_0ba21599 md5 of the tree: .*MATCH' "$L/setup_box4.log" 2> /dev/null; do
  grep -q 'ABORT' "$L/setup_box4.log" 2> /dev/null && fail "setup_box4.sh: $(grep ABORT "$L/setup_box4.log" | tail -n 1)"
  sleep 20
done
grep -q 'GIFT-Eval data md5 match' "$L/setup_box4.log" || fail "setup_box4.sh: no GIFT-Eval md5 match"
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "0. the base: $(grep -E 'md5 match|imports rc' "$L/setup_box4.log" | cut -c1-160 | paste -sd'|'); $CODE md5 $b"
# 1. the GPU tests (they run), the copy check
until [ "$(xb "pgrep -c -f 'gpu_tests4[.]sh'")" = 0 ]; do sleep 20; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_6ca9d28a_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
for g in 0 1; do
  f=$L/gpu_tests/gpu_tests_6ca9d28a_gpu$g.log
  for t in test_kernels test_sigreg_residual test_sigreg_f; do grep -q -E "end tests/$t\.py: rc 0" "$f" || fail "GPU tests: GPU $g $t: $(grep -E 'passed|failed|end tests' "$f" | paste -sd'|')"; done
  log "1. GPU $g: $(grep -E '^[0-9]+ (passed|failed)' "$f" | paste -sd'|')"
done
ev "GPU TESTS: 6ca9d28a test_kernels, test_sigreg_residual, test_sigreg_f rc 0 on GPUs 0 and 1"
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
# 3. the run folder
H=/workspace/cf528/$RUN; S=$W/../box_run4g/$RUN
xb "[ ! -e $H ]" || fail "$H exists on the box"
xb "mkdir -p /workspace/cf528" && timeout 600 rsync -a -e "ssh -p $P $O" "$S/" "$B:$H/" < /dev/null || fail "rsync of $RUN"
a=$(cd "$S" && bash -c "$SUMS"); b=$(xb "cd $H && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H md5 elisa $a, box $b"
log "3. $H md5 $a on both sides"
# 4. the GPUs and the queue
for g in 0 1; do
  u=$(xb "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $g is not free: $u"
done
xb "[ ! -e /workspace/runner4/jobs4.log ]" || fail "jobs4.log exists on the box"
scp -q -P "$P" $O "$W/jobs4.py" "$B:/workspace/runner4/jobs4.py" && scp -q -P "$P" $O "$W/jobs4g.json" "$B:/workspace/runner4/jobs4.json" || fail "no copy of jobs4.py"
xb "cd /workspace/runner4 && rm -f HOLD && setsid -f nohup python3 jobs4.py >> jobs4.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs4[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs4.py on the box"
ev "QUEUE START on $NAME: jobs4.py pid $jp"
xb "date -u +%FT%TZ > $H/go"
# 5. the trainer
pid=""; for i in $(seq 1 40); do pid=$(xb "cat $H/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xb "kill -0 $pid" && break; pid=""; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID"
for i in $(seq 1 60); do xb "grep -q -E '^\[ *[0-9]+\] loss=' $H/logs/train.log" && break; xb "kill -0 $pid" || break; sleep 15; done
envl=$(xb "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE|TORCHINDUCTOR_CACHE_DIR|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' | sed -E 's/^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.*/\\1=(set)/' | LC_ALL=C sort | paste -sd' '; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'")
want="CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/3clean"
log "5. the trainer PID $pid: $(head -n 1 <<< "$envl"); on GPU 0: $(sed -n 2p <<< "$envl")"
[ "$(head -n 1 <<< "$envl")" = "$want" ] || fail "the environment of the trainer: '$(head -n 1 <<< "$envl")', not '$want'"
[ "$(sed -n 2p <<< "$envl")" = 1 ] || fail "nvidia-smi does not list the trainer $pid on GPU 0"
C=$L/start_checks.txt
xb "grep -m 1 'run.sh: python3' $H/logs/train.log; grep -m 1 ' parameters, ' $H/logs/train.log; grep -m 1 '^first batch' $H/logs/train.log; grep -m 2 -E '^\[ *[0-9]+\] loss=' $H/logs/train.log; head -n 1 $H/checkpoints/${RUN}_losses.csv; sed -n 2,6p $H/checkpoints/${RUN}_losses.csv" > "$C"
hdr=$(grep -m 1 '^step,' "$C" | tr -d '\r')   # the csv module ends each line with \r\n
for c in sigreg_f_t sigreg_f_batch; do tr ',' '\n' <<< "$hdr" | grep -q -x "$c" || fail "the losses CSV has no column $c: $hdr"; done
grep -E '^[0-9]+,' "$C" | grep -q -i -E '(^|,)(nan|inf|-inf)(,|$)' && fail "a first loss row is not finite: $(grep -E '^[0-9]+,' "$C" | head -n 2)"
log "5. the first lines: $(paste -sd'|' "$C" | cut -c1-1500)"
ev "TRAINER START (3clean) on $NAME GPU 0: PID $pid; $(grep -m 1 ' parameters, ' "$C" | cut -c1-140); CSV columns: $hdr"
# 6. the puller
(cd "$W" && BOX=$B BOX_PORT=$P RUN3CLEAN=$RUN setsid -f nohup bash pull4.sh 3clean >> "$L/pull_3clean.log" 2>&1 < /dev/null)
log "6. the puller (logs/$NAME/pull_3clean.log)"
log "end"
