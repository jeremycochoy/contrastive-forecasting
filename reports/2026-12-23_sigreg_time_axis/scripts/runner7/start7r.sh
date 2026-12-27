#!/bin/bash
# cf#528 λ=1/10: the resume of lambda10 on a new box after a stop (the rule of the cf#528 orchestrator, 2026-12-27 10:4x UTC: "move at
# once to the next offer, and resume from the last save on elisa or in S3"). start7.sh with these changes:
#   3. resume7.sh in place of the rsync of box_run7/: the elisa mirror of the run folder to the box (md5 of the tree), with the
#      state of the jobs of the stop removed; then the args check on the box, as start7.sh.
#   5. The trainer resumes (supervise.sh: "resume from <the newest whole save>"): train.log has "resumed <save> at step N", and the
#      newest losses CSV (<run>_r<n>_losses.csv) starts at step N + 1. The checks of its first rows: finite, and loss = 9 x
#      l_align + the 4 SIGReg terms. No check against step 1 of run 3b.
# The text of start7.sh:
# cf#528 λ=1/10 (run_brief_lambda10.md; plan C of the cf#528 orchestrator, 2026-12-27 10:3x UTC): the start of lambda10 on cf-528j
# (1 x RTX 5090, the Hub stream). start6.sh of runner6 for one GPU, with no copy of GiftEvalPretrain. Each step must pass; a failure
# prints ABORT and ends.
#   0. setup_box7.sh has ended: the GIFT-Eval data md5 match, the trees code_33e5df3d_cdn (86bb314c...) and code_33e5df3d MATCH.
#   1. The GPU tests of the run tree on GPU 0 (gpu_tests7.sh: test_kernels, test_sigreg_residual): each test file rc 0 (the known
#      flaky test: the rule of runner6). The hash check of plan C (check_c.log, the head_lookahead.py of the run folder): 30 of 30
#      trainer batches = hash_box.txt, 20 of 20 head batches = head_hash_default.txt (the default stream on this box).
#   3. The run folder box_run7/<run> (make_run7.sh, HEAD_LA=4 TRAIN_LA=4, run_files/head_lookahead.py) to /workspace/cf528/<run>:
#      the md5 of the tree on both sides. The args check on the box: args_check7.py with the run.env of the box and run3b.env of
#      33e5df3d (the brief: only align_weight and run_name differ, 74 args equal): PASS.
#   4. GPU 0 is free. jobs7.py with jobs7.json (the head order and the cost guard of the orchestrator), then the file go.
#   5. The trainer: its PID, its environment (no HF_HUB_OFFLINE, no token, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HEAD_LOOKAHEAD=4 of
#      TRAIN_LOOKAHEAD), nvidia-smi lists it on GPU 0, its first lines (train_lookahead, no --data-root, --align-weight 2.25); the
#      losses CSV: its first rows are finite, loss = 9 x l_align + the 4 SIGReg terms (POOLED_WEIGHT 4 x --align-weight 2.25),
#      and at step 1 each term = the step-1 row of run 3b, and loss = the loss of run 3b - 31 x l_align (the brief).
#   6. The elisa puller: pull7.sh lambda10 (each save to elisa and S3, the 1k and 5k saves too).
#   bash start7r.sh >> logs/start7r.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
WT=/tmp/contrastive-forecasting-528; NAME=$LABEL
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
TAG=lambda10; RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
GPU=0; CODE=/workspace/code_33e5df3d_cdn; CODE_MD5=86bb314cdc8c743f64d40d986cd4ae60; REF=/workspace/code_33e5df3d
TERMS="sigreg_e sigreg_t sigreg_batch sigreg_residual"   # each at weight 1; l_align at weight 9
REF_CSV=$WT/reports/2026-12-23_sigreg_time_axis/results/$R3B/${R3B}_losses.csv.gz
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
L=$W/logs; mkdir -p "$L"
log() { echo "$(date -u +%FT%TZ) start7r: $*"; }
ev() { echo "$(date -u +%FT%TZ) $NAME $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
# a log of test_sigreg_residual with one failure only: the known flaky test
flaky_only() { grep -q -x '1 failed, 10 passed, 1 warning in [0-9.]*s' "$1" && [ "$(grep -c '^_ test_' "$1")" = 1 ] \
  && grep -q -E '^_ test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances _+$' "$1"; }
# 0. the base
grep -q 'GIFT-Eval data md5 match' "$L/setup_base_box.log" || fail "setup_base_box.sh: no GIFT-Eval md5 match"
for c in $CODE $REF; do grep -q "$c md5 of the tree: .*MATCH" "$L/setup_box7.log" || fail "setup_box7.sh: no MATCH of $c"; done
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "0. $CODE md5 $b"
# 1. the GPU tests, the hash check of plan C
until [ "$(xb "pgrep -c -f 'gpu_tests7[.]sh'")" = 0 ]; do sleep 20; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
sha=33e5df3d_cdn; f=$L/gpu_tests/gpu_tests_${sha}_gpu$GPU.log
for t in test_kernels test_sigreg_residual; do
  grep -q -E "end tests/$t\.py: rc 0" "$f" && continue
  # The known flaky test of 33e5df3d (runner6: each failed run has that one failure only, and 3 or more new runs of the file have rc 0)
  if [ "$t" = test_sigreg_residual ] && flaky_only "$f" && [ "$(cat "$L"/gpu_tests/gpu_tests_${sha}_gpu${GPU}_rerun[0-9]*.log 2> /dev/null | grep -c -E "end tests/$t\.py: rc 0")" -ge 3 ]; then
    bad=0; n=0; ok=0
    for r in "$L"/gpu_tests/gpu_tests_${sha}_gpu${GPU}_rerun[0-9]*.log; do
      n=$((n + 1)); grep -q -E "end tests/$t\.py: rc 0" "$r" && { ok=$((ok + 1)); continue; }
      flaky_only "$r" || bad=$((bad + 1))
    done
    [ "$bad" = 0 ] && { log "1. $sha GPU $GPU $t: the known flaky test failed in the first run; $ok of $n new runs of the file rc 0, the others failed on that test only"; continue; }
  fi
  fail "GPU tests: $sha GPU $GPU $t: $(grep -E 'passed|failed|end tests' "$f" | paste -sd'|')"
done
log "1. $sha GPU $GPU: $(grep -E '^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$f" | paste -sd'|')"
ev "GPU TESTS: $sha test_kernels, test_sigreg_residual on GPU $GPU: $(grep -E '^[0-9]+ (passed|failed)' "$f" | paste -sd'|')"
scp -q -P "$P" $O "$B:/workspace/runner7/check_c/check_c.log" "$L/check_c.log" || fail "no copy of check_c.log"
grep -q -x 'trainer: 30 of 30 = hash_box.txt; head: 20 of 20 = head_hash_default.txt' "$L/check_c.log" || fail "the hash check of plan C: $(tail -n 2 "$L/check_c.log" | paste -sd'|')"
ev "HASH CHECK (plan C, the head_lookahead.py of the run folder): 30 of 30 trainer batches = hash_box.txt, 20 of 20 head batches = head_hash_default.txt"
# 3. the run folder (resume7.sh: the elisa mirror), then the args check on the box
H=/workspace/cf528/$RUN
bash "$W/resume7.sh" > "$L/resume7.log" 2>&1 || fail "resume7.sh: $(tail -n 3 "$L/resume7.log" | paste -sd'|')"
grep -q 'resume7: end' "$L/resume7.log" || fail "resume7.sh did not end: $(tail -n 2 "$L/resume7.log" | paste -sd'|')"
ev "RESUME FOLDER on $NAME: $(grep -E 'the newest whole save|1\. |moved to' "$L/resume7.log" | sed -E 's/^[^ ]+ resume7: //' | cut -c1-260 | paste -sd';')"
scp -q -P "$P" $O "$W/args_check7.py" "$B:/workspace/runner7/" && scp -q -P "$P" $O "$L/run3b_33e5df3d.env" "$B:/workspace/runner7/run3b.env" || fail "no copy of args_check7.py"
T=600 xb "cd /workspace/runner7 && python3 args_check7.py $TAG $H/run.env $CODE /workspace/runner7/run3b.env $REF" > "$L/args_check_${TAG}_box.txt" 2>&1
grep -q -x "args check $TAG: PASS" "$L/args_check_${TAG}_box.txt" || fail "args check on the box: $(tail -n 3 "$L/args_check_${TAG}_box.txt" | paste -sd'|')"
ev "ARGS CHECK PASS on the box: $(grep -E 'args equal|: allowed|keys in both' "$L/args_check_${TAG}_box.txt" | sed -E 's/^ +//; s/: reference .{80,}: allowed$/: allowed/' | paste -sd';')"
# 4. the GPU and the queue
u=$(xb "nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $GPU is not free: $u"
xb "[ ! -e /workspace/runner7/jobs7.log ]" || fail "jobs7.log exists on the box"
scp -q -P "$P" $O "$W/jobs7.py" "$W/jobs7.json" "$B:/workspace/runner7/" || fail "no copy of jobs7.py"
xb "cd /workspace/runner7 && rm -f HOLD && setsid -f nohup python3 jobs7.py >> jobs7.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs7[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs7.py on the box"
ev "QUEUE START on $NAME: jobs7.py pid $jp"
xb "date -u +%FT%TZ > $H/go"
CSV0=$(xb "ls -t $H/checkpoints/*_losses.csv 2> /dev/null | head -n 1")   # the CSV of the stopped box (the resume writes a new one)
# 5. the trainer
pid=""; for i in $(seq 1 40); do pid=$(xb "cat $H/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xb "kill -0 $pid" && break; pid=""; sleep 15; done
[ -n "$pid" ] || fail "$TAG: no trainer PID"
CSV=""; for i in $(seq 1 80); do CSV=$(xb "ls -t $H/checkpoints/*_losses.csv | head -n 1"); if [ -n "$CSV" ] && [ "$CSV" != "$CSV0" ]; then n=$(xb "grep -c -E '^[0-9]+,' $CSV 2> /dev/null" | head -n 1); [ "${n:-0}" -ge 6 ] 2> /dev/null && break; fi; xb "kill -0 $pid" || break; sleep 15; done
[ -n "$CSV" ] && [ "$CSV" != "$CSV0" ] || fail "$TAG: no new losses CSV after the resume (newest: $CSV)"
envl=$(xb "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|HF_HUB_DISABLE_IMPLICIT_TOKEN|HEAD_LOOKAHEAD|HEAD_READ_THREADS|HEAD_READ_PIECE|PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE|TORCHINDUCTOR_CACHE_DIR|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' | sed -E 's/^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.*/\\1=(set)/' | LC_ALL=C sort | paste -sd' '; nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'")
want="CUDA_VISIBLE_DEVICES=$GPU HEAD_LOOKAHEAD=4 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG"
log "5. $TAG: the trainer PID $pid: $(head -n 1 <<< "$envl"); on GPU $GPU: $(sed -n 2p <<< "$envl")"
[ "$(head -n 1 <<< "$envl")" = "$want" ] || fail "$TAG: the environment of the trainer: '$(head -n 1 <<< "$envl")', not '$want'"
[ "$(sed -n 2p <<< "$envl")" = 1 ] || fail "$TAG: nvidia-smi does not list the trainer $pid on GPU $GPU"
C=$L/start_checks_$TAG.txt
xb "grep 'run.sh: python3' $H/logs/train.log | tail -n 1; grep '^train_lookahead: ' $H/logs/train.log | tail -n 1; grep '^resumed ' $H/logs/train.log | tail -n 1; grep 'the GPU generator' $H/logs/train.log | tail -n 1; tail -n 2 $H/logs/supervise.log; tr '\\0' ' ' < /proc/$pid/cmdline; echo; grep ' parameters, ' $H/logs/train.log | tail -n 1; echo CSV \$(basename $CSV); head -n 1 $CSV; sed -n 2,6p $CSV" > "$C"
grep -q -F -- " --align-weight 2.25 " "$C" || fail "$TAG: the command of train.log has no --align-weight 2.25"
grep -q -F -- "--data-root" "$C" && fail "$TAG: the command has --data-root"
grep -q -F "Hub token: no" "$C" || fail "$TAG: run.sh does not say 'Hub token: no'"
grep -q -x 'train_lookahead: 4 chunks in flight for each large family, 32 read threads' "$C" || fail "$TAG: no line train_lookahead: 4 chunks ... 32 read threads"
RES=$(grep -m 1 '^resumed ' "$C"); [ -n "$RES" ] || fail "$TAG: no line 'resumed <save> at step N' in train.log"
STEP=$(sed -n 's/^resumed .* at step \([0-9]*\)$/\1/p' <<< "$RES")
grep -q -E -- "--resume [^ ]+_${STEP:0:-3}k\.pth" "$C" || fail "$TAG: the command has no --resume of the save of step $STEP"
first=$(grep -E '^[0-9]+,' "$C" | head -n 1 | cut -d, -f1); [ "$first" = $((STEP + 1)) ] || fail "$TAG: the new CSV starts at step $first, not $((STEP + 1))"
grep -q -E "^python3 $H/train_lookahead[.]py $CODE/train[.]py " "$C" || fail "$TAG: the process $pid is not train_lookahead.py with $CODE/train.py"
hdr=$(grep -m 1 '^step,' "$C" | tr -d '\r')   # the csv module ends each line with \r\n
for c in loss l_align $TERMS; do tr ',' '\n' <<< "$hdr" | grep -q -x "$c" || fail "$TAG: the losses CSV has no column $c: $hdr"; done
grep -E '^[0-9]+,' "$C" | grep -q -i -E '(^|,)(nan|inf|-inf)(,|$)' && fail "$TAG: a first loss row is not finite: $(grep -E '^[0-9]+,' "$C" | head -n 2)"
sum=$(python3 - "$C" "$REF_CSV" $TERMS <<'PY'
import csv, gzip, sys
rows = [l.strip() for l in open(sys.argv[1]) if l.strip()]
i = next(n for n, l in enumerate(rows) if l.startswith("step,"))
data = list(csv.DictReader(rows[i:]))
terms = sys.argv[3:]
worst = 0.0
for r in data:
    loss = float(r["loss"]); parts = 9 * float(r["l_align"]) + sum(float(r[k]) for k in terms)
    worst = max(worst, abs(loss - parts) / max(abs(loss), 1e-9))
    print(f"step {r['step']}: loss {loss:.4f}, 9 x l_align + SIGReg terms {parts:.4f}")
print(f"WORST {worst:.2e} over {len(data)} rows")
PY
)
log "5. $TAG: $(paste -sd'|' <<< "$sum")"
w=$(sed -n 's/^WORST \([^ ]*\) over \([0-9]*\) rows$/\1 \2/p' <<< "$sum")
python3 -c "import sys; w, n = float(sys.argv[1]), int(sys.argv[2]); sys.exit(0 if n >= 3 and w < 1e-4 else 1)" $w || fail "$TAG: loss is not 9 x l_align + the SIGReg terms: $(paste -sd'|' <<< "$sum")"
log "5. $TAG: the first lines: $(paste -sd'|' "$C" | cut -c1-1800)"
ev "TRAINER RESUME ($TAG) on $NAME GPU $GPU: PID $pid; $RES; new CSV $(grep -m 1 '^CSV ' "$C" | cut -c5-) from step $first; loss = 9 x l_align + the SIGReg terms (its first 5 rows: max relative gap $(cut -d' ' -f1 <<< "$w"))"
# 6. the puller
(cd "$W" && setsid -f nohup bash pull7.sh $TAG >> "$L/pull_$TAG.log" 2>&1 < /dev/null)
log "6. the puller of $TAG (logs/pull_$TAG.log)"
log "end"
