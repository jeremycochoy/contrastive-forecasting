#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): the start of c144 on cf-528i (2 x RTX 5090). start5.sh of runner5 for one run.
# GPU 0: the trainer. GPU 1: heads and scores (jobs6.py, with a score-only slot on GPU 1). Each step must pass; a failure prints
# ABORT and ends.
#   0. setup_box6.sh has ended: the GIFT-Eval data md5 match, the code tree 33e5df3d MATCH (md5 4045c5bf...).
#   1. The GPU tests (started by hand during the copy, each with a compile cache of its own): 33e5df3d on GPUs 0 and 1
#      (test_kernels, test_sigreg_residual): each test file rc 0 (the known flaky test: see below).
#      The copy (3 end lines rc 0), then check_local_copy.py --sha256 (PASS).
#   2. (no RAM copy of the GIFT-Eval data: the disk of cf-528i is fast, as on cf-528h)
#   3. The run folder box_run6/<run> (make_run6.sh) to /workspace/cf528/<run>: the md5 of the tree on both sides. New: the args
#      check on the box (the brief): args_check6.py with the box copies of the run.env of c144 and of run 3b, code 33e5df3d: PASS.
#   4. The 2 GPUs are free. jobs6.py with jobs6.json, then the file go: the trainer.
#   5. The trainer: its PID, its environment, nvidia-smi lists it on GPU 0, its first lines; the command has --residual-variance
#      1.44; the losses CSV has the terms of the run, its first rows are finite, and loss = 40 x l_align + the sum of the SIGReg
#      terms (the weights of RSphere λ=1/41: POOLED_WEIGHT 4 x --align-weight 10 for L_align, 1 for each SIGReg term).
#   6. The elisa puller: pull6.sh c144 (each save to elisa and S3, the 1k and 5k saves too).
#   bash start6.sh >> logs/start6.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
WT=/tmp/contrastive-forecasting-528; NAME=$LABEL
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
TAG=c144; RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k
GPU=0; CODE=/workspace/code_33e5df3d; CODE_MD5=4045c5bf525f603d15093bdd087b6c3a
TERMS="sigreg_e sigreg_t sigreg_batch sigreg_residual"   # each at weight 1; l_align at weight 40
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
L=$W/logs; mkdir -p "$L"
log() { echo "$(date -u +%FT%TZ) start6: $*"; }
ev() { echo "$(date -u +%FT%TZ) $NAME $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
# a log of test_sigreg_residual with one failure only: the known flaky test
flaky_only() { grep -q -x '1 failed, 10 passed, 1 warning in [0-9.]*s' "$1" && [ "$(grep -c '^_ test_' "$1")" = 1 ] \
  && grep -q -E '^_ test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances _+$' "$1"; }
# 0. the base
grep -q 'GIFT-Eval data md5 match' "$L/setup_base_box.log" || fail "setup_base_box.sh: no GIFT-Eval md5 match"
grep -q "$CODE md5 of the tree: .*MATCH" "$L/setup_box6.log" || fail "setup_box6.sh: no MATCH of $CODE"
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "0. $CODE md5 $b"
# 1. the GPU tests (they run), the copy check
until [ "$(xb "pgrep -c -f 'gpu_tests6[.]sh'")" = 0 ]; do sleep 20; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
for g in 0 1; do
  sha=33e5df3d; f=$L/gpu_tests/gpu_tests_${sha}_gpu$g.log
  for t in test_kernels test_sigreg_residual; do
    grep -q -E "end tests/$t\.py: rc 0" "$f" && continue
    # The known flaky test of 33e5df3d (runner3b, 2026-12-25: L.projections draws with no seed, 14.5 % of the draws fail; the
    # orchestrator: do not stop, it tests no code path of the run; the brief of c144: "run the file again, and do not stop for
    # it"). start5.sh accepted one failure and 3 new runs with rc 0. cf-528i GPU 0, 21:27 UTC: the first run and new run 3
    # failed on that test only; new runs 1, 2, 4 and 5 passed. Thus the rule of runner6: each failed run (the first and the new
    # runs) has that one failure only, and 3 or more new runs of the file have rc 0.
    if [ "$t" = test_sigreg_residual ] && flaky_only "$f" && [ "$(cat "$L"/gpu_tests/gpu_tests_${sha}_gpu${g}_rerun[0-9]*.log 2> /dev/null | grep -c -E "end tests/$t\.py: rc 0")" -ge 3 ]; then
      bad=0; n=0; ok=0
      for r in "$L"/gpu_tests/gpu_tests_${sha}_gpu${g}_rerun[0-9]*.log; do
        n=$((n + 1)); grep -q -E "end tests/$t\.py: rc 0" "$r" && { ok=$((ok + 1)); continue; }
        flaky_only "$r" || bad=$((bad + 1))
      done
      [ "$bad" = 0 ] && { log "1. $sha GPU $g $t: the known flaky test failed in the first run; $ok of $n new runs of the file rc 0, the others failed on that test only"; continue; }
    fi
    fail "GPU tests: $sha GPU $g $t: $(grep -E 'passed|failed|end tests' "$f" | paste -sd'|')"
  done
  log "1. $sha GPU $g: $(grep -E '^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$f" | paste -sd'|')"
done
ev "GPU TESTS: 33e5df3d test_kernels, test_sigreg_residual rc 0 on GPUs 0 and 1"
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
# 3. the run folder, then the args check on the box
H=/workspace/cf528/$RUN; S=$W/../box_run6/$RUN
[ ! -e "/home/jupyter/cf_runs/cf-528/$RUN" ] || fail "the elisa folder of $TAG exists: /home/jupyter/cf_runs/cf-528/$RUN"
xb "[ ! -e $H ]" || fail "$H exists on the box"
xb "mkdir -p /workspace/cf528" && timeout 600 rsync -a -e "ssh -p $P $O" "$S/" "$B:$H/" < /dev/null || fail "rsync of $RUN"
a=$(cd "$S" && bash -c "$SUMS"); b=$(xb "cd $H && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H md5 elisa $a, box $b"
log "3. $TAG: $H md5 $a on both sides"
xb "mkdir -p /workspace/runner6" && scp -q -P "$P" $O "$W/args_check6.py" "$B:/workspace/runner6/" \
  && scp -q -P "$P" $O "/home/jupyter/cf_runs/cf-528/box_run/$R3B/run.env" "$B:/workspace/runner6/run3b_run.env" || fail "no copy of args_check6.py"
T=600 xb "cd /workspace/runner6 && python3 args_check6.py $TAG $H/run.env $CODE /workspace/runner6/run3b_run.env $CODE" > "$L/args_check_${TAG}_box.txt" 2>&1
grep -q -x "args check $TAG: PASS" "$L/args_check_${TAG}_box.txt" || fail "args check on the box: $(tail -n 3 "$L/args_check_${TAG}_box.txt" | paste -sd'|')"
ev "ARGS CHECK PASS on the box: $(grep -E 'args equal|: allowed' "$L/args_check_${TAG}_box.txt" | sed -E 's/^ +//; s/: reference .{80,}: allowed$/: allowed/' | paste -sd';')"
# 4. the GPUs and the queue
for g in 0 1; do
  u=$(xb "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $g is not free: $u"
done
xb "[ ! -e /workspace/runner6/jobs6.log ]" || fail "jobs6.log exists on the box"
scp -q -P "$P" $O "$W/jobs6.py" "$W/jobs6.json" "$B:/workspace/runner6/" || fail "no copy of jobs6.py"
xb "cd /workspace/runner6 && rm -f HOLD && setsid -f nohup python3 jobs6.py >> jobs6.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs6[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs6.py on the box"
ev "QUEUE START on $NAME: jobs6.py pid $jp"
xb "date -u +%FT%TZ > $H/go"
# 5. the trainer
pid=""; for i in $(seq 1 40); do pid=$(xb "cat $H/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xb "kill -0 $pid" && break; pid=""; sleep 15; done
[ -n "$pid" ] || fail "$TAG: no trainer PID"
for i in $(seq 1 60); do n=$(xb "grep -c -E '^[0-9]+,' $H/checkpoints/${RUN}_losses.csv 2> /dev/null" | head -n 1); [ "${n:-0}" -ge 6 ] 2> /dev/null && break; xb "kill -0 $pid" || break; sleep 15; done
envl=$(xb "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE|TORCHINDUCTOR_CACHE_DIR|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=' | sed -E 's/^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.*/\\1=(set)/' | LC_ALL=C sort | paste -sd' '; nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'")
want="CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/$TAG"
log "5. $TAG: the trainer PID $pid: $(head -n 1 <<< "$envl"); on GPU $GPU: $(sed -n 2p <<< "$envl")"
[ "$(head -n 1 <<< "$envl")" = "$want" ] || fail "$TAG: the environment of the trainer: '$(head -n 1 <<< "$envl")', not '$want'"
[ "$(sed -n 2p <<< "$envl")" = 1 ] || fail "$TAG: nvidia-smi does not list the trainer $pid on GPU $GPU"
C=$L/start_checks_$TAG.txt
xb "grep -m 1 'run.sh: python3' $H/logs/train.log; grep -m 1 ' parameters, ' $H/logs/train.log; grep -m 1 '^first batch' $H/logs/train.log; grep -m 2 -E '^\[ *[0-9]+\] loss=' $H/logs/train.log; head -n 1 $H/checkpoints/${RUN}_losses.csv; sed -n 2,6p $H/checkpoints/${RUN}_losses.csv" > "$C"
grep -q -F -- " --residual-variance 1.44 " "$C" || fail "$TAG: the command of train.log has no --residual-variance 1.44"
grep -q -F -- " --align-weight " "$C" && fail "$TAG: the command of train.log has an --align-weight flag"
hdr=$(grep -m 1 '^step,' "$C" | tr -d '\r')   # the csv module ends each line with \r\n
for c in loss l_align $TERMS; do tr ',' '\n' <<< "$hdr" | grep -q -x "$c" || fail "$TAG: the losses CSV has no column $c: $hdr"; done
grep -E '^[0-9]+,' "$C" | grep -q -i -E '(^|,)(nan|inf|-inf)(,|$)' && fail "$TAG: a first loss row is not finite: $(grep -E '^[0-9]+,' "$C" | head -n 2)"
sum=$(python3 - "$C" $TERMS <<'PY'
import csv, sys
rows = [l.strip() for l in open(sys.argv[1]) if l.strip()]
i = next(n for n, l in enumerate(rows) if l.startswith("step,"))
data = list(csv.DictReader(rows[i:]))
worst = 0.0
for r in data:
    loss = float(r["loss"]); terms = 40 * float(r["l_align"]) + sum(float(r[k]) for k in sys.argv[2:])
    worst = max(worst, abs(loss - terms) / max(abs(loss), 1e-9))
    print(f"step {r['step']}: loss {loss:.4f}, 40 x l_align + SIGReg terms {terms:.4f}")
print(f"WORST {worst:.2e} over {len(data)} rows")
PY
)
log "5. $TAG: $(paste -sd'|' <<< "$sum")"
w=$(sed -n 's/^WORST \([^ ]*\) over \([0-9]*\) rows$/\1 \2/p' <<< "$sum")
python3 -c "import sys; w, n = float(sys.argv[1]), int(sys.argv[2]); sys.exit(0 if n >= 3 and w < 1e-4 else 1)" $w || fail "$TAG: loss is not 40 x l_align + the SIGReg terms: $(paste -sd'|' <<< "$sum")"
log "5. $TAG: the first lines: $(paste -sd'|' "$C" | cut -c1-1500)"
ev "TRAINER START ($TAG) on $NAME GPU $GPU: PID $pid; $(grep -m 1 ' parameters, ' "$C" | cut -c1-140); loss = 40 x l_align + the SIGReg terms (rows 1 to 5: max relative gap $(cut -d' ' -f1 <<< "$w"))"
# 6. the puller
(cd "$W" && setsid -f nohup bash pull6.sh $TAG >> "$L/pull_$TAG.log" 2>&1 < /dev/null)
log "6. the puller of $TAG (logs/pull_$TAG.log)"
log "end"
