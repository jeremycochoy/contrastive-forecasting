#!/bin/bash
# cf#528 λ=1/100: the resume of lambda100 on a new box after a stop (the brief: "If the box stops, rent the next offer and resume the
# trainer from its last save (--resume). Write the step of the resume in the notes"). start8.sh with the changes of start7r.sh of
# runner7:
#   3. resume8.sh in place of the rsync of box_run8/: the elisa mirror of the run folder to the box (md5 of the tree), with the
#      state of the jobs of the stop removed; then the args check on the box, as start8.sh. Step 3 comes before step 2: the cost
#      needs the step of the resume.
#   2. The cost: EXTRA_USD (the USD of the stopped boxes) + this box from RENT at PRICE, + the trainer from the step of the resume.
#      jobs8.json gets the guard of this box (extra_usd EXTRA_USD, rent_utc RENT, the price PRICE).
#   5. The trainer resumes (supervise.sh: "resume from <the newest whole save>"): train.log has "resumed <save> at step N", and the
#      newest losses CSV (<run>_r<n>_losses.csv) starts at step N + 1. The checks of its first rows: finite, and loss = 0.01 x the
#      4 SIGReg terms + 0.99 x l_align. No check against step 1 of λ=1/10.
#   PRICE=<USD/h> RENT=<UTC of the rent> EXTRA_USD=<USD> bash start8r.sh >> logs/start8r.log 2>&1
# The text of start8.sh:
# cf#528 λ=1/100 (run_brief_lambda100.md): the start of lambda100 on cf-528n (1 x RTX 5090, on demand, the Hub stream). start7.sh of
# runner7 for this run. Each step must pass; a failure prints ABORT and ends.
#   0. setup_box8.sh has ended: the GIFT-Eval data md5 match, the trees code_c2d3a0da (61cde1ab...) and code_33e5df3d MATCH.
#   1. The GPU tests of the run tree on GPU 0 (gpu_tests8.sh: test_kernels, test_sigreg_residual, test_lambda): each test file rc 0
#      (the known flaky test of test_sigreg_residual: the rule of runner6). The stream test (measure8.sh, the brief): the 30 hashes
#      of stream_hash.py = hash_box.txt of cf-528j, and 5 batches/s or more after batch 10; the hash check of the stream path of
#      the run folder: 30 of 30 trainer batches, 20 of 20 head batches.
#   2. The credit (vastrun-balance, the brief: "Read the credit before the trainer") and the cost forecast (the brief: "before each
#      new step that adds hours ... compute the total so far and the total at the end"): the USD so far at the price of the box,
#      plus the trainer (80,000 steps at 7.83 steps/s of λ=1/10, + 0.05 h), the 80k head (15,000 steps at 3.78 steps/s, + 0.05 h),
#      the 3 scores (0.25 h) and the end (0.15 h). Above 5.5 USD: ABORT (send the numbers, wait for the answer). The credit
#      forecast: the credit minus this box and the other boxes of the account (vastrun-status) up to the end.
#   3. The run folder box_run8/<run> (make_run8.sh) to /workspace/cf528/<run>: the md5 of the tree on both sides. The args check on
#      the box: args_check8.py with the run.env of the box and run3b.env of c2d3a0da (the brief: only align_weight, sigreg_lambda
#      and run_name differ): PASS.
#   4. GPU 0 is free. jobs8.py with jobs8.json (the 80k head, the score gate, the cost guard), then the file go.
#   5. The trainer: its PID, its environment (no HF_HUB_OFFLINE, no token, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HEAD_LOOKAHEAD=4 of
#      TRAIN_LOOKAHEAD), nvidia-smi lists it on GPU 0, its first lines (train_lookahead, no --data-root, --lambda 0.01); the losses
#      CSV: its first rows are finite, loss = 0.01 x the 4 SIGReg terms + 0.99 x l_align, and at step 1 each term = the step-1 row
#      of RSphere λ=1/10 (results/<λ=1/10 run>/<run>_losses.csv.gz: the same seed, rows and init; the brief).
#   6. The elisa puller: pull8.sh lambda100 (each save to elisa and S3).
#   bash start8.sh >> logs/start8.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
WT=/tmp/contrastive-forecasting-528; NAME=$LABEL
R10=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
TAG=lambda100; RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
GPU=0; CODE=/workspace/code_c2d3a0da; CODE_MD5=61cde1ab98b3b9901da7965522ccbd0e; REF=/workspace/code_33e5df3d
TERMS="sigreg_e sigreg_t sigreg_batch sigreg_residual"   # each at weight 0.01 (lambda); l_align at 0.99 (1 - lambda)
REF_CSV=$WT/reports/2026-12-23_sigreg_time_axis/results/$R10/${R10}_losses.csv.gz
PRICE=${PRICE:?}; RENT=${RENT:?}; EXTRA_USD=${EXTRA_USD:?}; LIMIT=5.5
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
L=$W/logs; mkdir -p "$L"
log() { echo "$(date -u +%FT%TZ) start8r: $*"; }
ev() { echo "$(date -u +%FT%TZ) $NAME $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "START ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
# a log of test_sigreg_residual with one failure only: the known flaky test
flaky_only() { grep -q -E '^1 failed, [0-9]+ passed' "$1" && [ "$(grep -c '^_ test_' "$1")" = 1 ] \
  && grep -q -E '^_ test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances _+$' "$1"; }
# 0. the base
grep -q 'GIFT-Eval data md5 match' "$L/setup_base_box.log" || fail "setup_base_box.sh: no GIFT-Eval md5 match"
for c in $CODE $REF; do grep -q "$c md5 of the tree: .*MATCH" "$L/setup_box8.log" || fail "setup_box8.sh: no MATCH of $c"; done
b=$(xb "cd $CODE && $SUMS"); [ "$b" = "$CODE_MD5" ] || fail "$CODE md5 $b, not $CODE_MD5"
log "0. $CODE md5 $b"
# 1. the GPU tests, the stream test
until [ "$(xb "pgrep -c -f 'gpu_tests8[.]sh'")" = 0 ]; do sleep 20; done
mkdir -p "$L/gpu_tests"; scp -q -P "$P" $O "$B:/workspace/logs/gpu_tests_*.log" "$L/gpu_tests/" || fail "no copy of the GPU test logs"
sha=c2d3a0da; f=$L/gpu_tests/gpu_tests_${sha}_gpu$GPU.log
for t in test_kernels test_sigreg_residual test_lambda; do
  grep -q -E "end tests/$t\.py: rc 0" "$f" && continue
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
ev "GPU TESTS: $sha test_kernels, test_sigreg_residual, test_lambda on GPU $GPU: $(grep -E '^[0-9]+ (passed|failed)' "$f" | paste -sd'|')"
scp -q -P "$P" $O "$B:/workspace/runner8/logs/measure8.log" "$L/measure8.log" || fail "no copy of measure8.log"
grep -q 'measure8: 1. the 30 hashes = hash_box.txt of cf-528j$' "$L/measure8.log" || fail "the stream test: $(grep -E '1\. (HASH|the 30)' "$L/measure8.log")"
rate=$(sed -n 's/^after batch 10: \([0-9.]*\) batches\/s.*/\1/p' "$L/measure8.log" | head -n 1)
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 5 else 1)" "${rate:-0}" || fail "the stream test: ${rate:-no} batches/s, below 5 (send the rate, wait for the answer)"
grep -q 'measure8: 2. trainer: 30 of 30 = hash_box.txt of cf-528j; head: 20 of 20 = head_hash_default.txt of cf-528j$' "$L/measure8.log" || fail "the hash check of the run folder path: $(grep '2. trainer:' "$L/measure8.log")"
ev "STREAM TEST: stream_hash.py, 30 of 30 hashes = hash_box.txt of cf-528j, $rate batches/s after batch 10; the run folder path: 30 of 30 trainer batches, 20 of 20 head batches"
# 3. the run folder (resume8.sh: the elisa mirror), then the args check on the box
H=/workspace/cf528/$RUN
bash "$W/resume8.sh" > "$L/resume8.log" 2>&1 || fail "resume8.sh: $(tail -n 3 "$L/resume8.log" | paste -sd'|')"
grep -q 'resume8: end' "$L/resume8.log" || fail "resume8.sh did not end: $(tail -n 2 "$L/resume8.log" | paste -sd'|')"
ev "RESUME FOLDER on $NAME: $(grep -E 'the newest whole save|1\. |moved to' "$L/resume8.log" | sed -E 's/^[^ ]+ resume8: //' | cut -c1-260 | paste -sd';')"
KSTEP=$(sed -n 's/.*(the step of the resume: \([0-9]*\)k).*/\1/p' "$L/resume8.log" | tail -n 1); [ -n "$KSTEP" ] || fail "no step of the resume in resume8.log"
scp -q -P "$P" $O "$W/args_check8.py" "$B:/workspace/runner8/" && scp -q -P "$P" $O "$L/run3b_c2d3a0da.env" "$B:/workspace/runner8/run3b.env" || fail "no copy of args_check8.py"
T=600 xb "cd /workspace/runner8 && python3 args_check8.py $TAG $H/run.env $CODE /workspace/runner8/run3b.env $REF" > "$L/args_check_${TAG}_box.txt" 2>&1
grep -q -x "args check $TAG: PASS" "$L/args_check_${TAG}_box.txt" || fail "args check on the box: $(tail -n 3 "$L/args_check_${TAG}_box.txt" | paste -sd'|')"
ev "ARGS CHECK PASS on the box: $(grep -E 'args equal|: allowed|keys in both' "$L/args_check_${TAG}_box.txt" | sed -E 's/^ +//; s/: reference .{80,}: allowed$/: allowed/' | paste -sd';')"
# 2. the credit and the cost forecast
{ date -u +%FT%TZ; vastrun-balance 2>&1; vastrun-status 2>&1; } > "$L/balance_before_trainer.txt"
fc=$(python3 - "$L/balance_before_trainer.txt" "$PRICE" "$RENT" "$LIMIT" "$ID" "$EXTRA_USD" "$KSTEP" <<'PY'
import calendar, re, sys, time
text = open(sys.argv[1]).read(); price, limit, me = float(sys.argv[2]), float(sys.argv[4]), sys.argv[5]
extra, kstep = float(sys.argv[6]), int(sys.argv[7])
credit = float(re.search(r"Credit:\s+\$(-?[0-9.]+)", text).group(1))
others = sum(float(m.group(2)) for m in re.finditer(r"^(\d+)\s+\S+\s+running\s.*?\$([0-9.]+)\s+\$[0-9.]+", text, re.M) if m.group(1) != me)
now = time.time(); rent = calendar.timegm(time.strptime(sys.argv[3], "%Y-%m-%dT%H:%M:%SZ"))
so_far = extra + (now - rent) / 3600 * price
train_h = (80000 - 1000 * kstep) / 7.83 / 3600 + 0.05
left_h = train_h + 15000 / 3.78 / 3600 + 0.05 + 0.25 + 0.15
total = so_far + left_h * price
credit_end = credit - left_h * (price + others)
print(f"{'OK' if total <= limit else 'ABOVE'} so far {so_far:.2f} USD ({extra} USD of the stopped boxes + {(now - rent) / 3600:.2f} h at {price} USD/h); the rest {left_h:.2f} h "
      f"(trainer from {kstep}k {train_h:.2f} h, head 1.15 h, scores 0.25 h, end 0.15 h): total at the end {total:.2f} USD (limit {limit}); credit {credit:.2f} USD, "
      f"other boxes {others:.4f} USD/h: credit at the end {credit_end:.2f} USD")
PY
)
log "2. $fc"
[ "${fc%% *}" = OK ] || fail "the cost forecast: $fc"
ev "COST before the trainer resume: ${fc#* }"
python3 - "$W/jobs8.json" "$EXTRA_USD" "$RENT" "$PRICE" <<'PY' || fail "no jobs8.json for this box"
import json, os, sys
p, extra, rent, price = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
c = json.load(open(p)); c["guard"].update(extra_usd=extra, rent_utc=rent, prices=[[rent, price]])
json.dump(c, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
PY
log "2. jobs8.json: the guard of this box: $(python3 -c "import json; print(json.load(open('$W/jobs8.json'))['guard'])")"
# 4. the GPU and the queue
u=$(xb "nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${u% *}" -lt 1000 ] 2> /dev/null && [ "${u#* }" = 0 ] || fail "GPU $GPU is not free: $u"
xb "[ ! -e /workspace/runner8/jobs8.log ]" || fail "jobs8.log exists on the box"
scp -q -P "$P" $O "$W/jobs8.py" "$W/jobs8.json" "$B:/workspace/runner8/" || fail "no copy of jobs8.py"
xb "cd /workspace/runner8 && rm -f HOLD && setsid -f nohup python3 jobs8.py >> jobs8.log 2>&1 < /dev/null"
sleep 3; jp=$(xb "pgrep -f '^python3 jobs8[.]py'" | head -n 1); [ -n "$jp" ] || fail "no jobs8.py on the box"
ev "QUEUE START on $NAME: jobs8.py pid $jp"
xb "date -u +%FT%TZ > $H/go"
# 5. the trainer
CSV0=$(xb "ls -t $H/checkpoints/*_losses.csv 2> /dev/null | head -n 1")   # the CSV of the stopped box (the resume writes a new one)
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
RES=$(grep -m 1 '^resumed ' "$C"); [ -n "$RES" ] || fail "$TAG: no line 'resumed <save> at step N' in train.log"
STEP=$(sed -n 's/^resumed .* at step \([0-9]*\)$/\1/p' <<< "$RES")
grep -q -E -- "--resume [^ ]+_${STEP:0:-3}k\.pth" "$C" || fail "$TAG: the command has no --resume of the save of step $STEP"
first=$(grep -E '^[0-9]+,' "$C" | head -n 1 | cut -d, -f1); [ "$first" = $((STEP + 1)) ] || fail "$TAG: the new CSV starts at step $first, not $((STEP + 1))"
grep -q -F -- " --lambda 0.01 " "$C" || fail "$TAG: the command of train.log has no --lambda 0.01"
grep -q -F -- "--data-root" "$C" && fail "$TAG: the command has --data-root"
grep -q -F -- "--align-weight" "$C" && fail "$TAG: the command has --align-weight"
grep -q -F "Hub token: no" "$C" || fail "$TAG: run.sh does not say 'Hub token: no'"
grep -q -x 'train_lookahead: 4 chunks in flight for each large family, 32 read threads' "$C" || fail "$TAG: no line train_lookahead: 4 chunks ... 32 read threads"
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
    loss = float(r["loss"]); parts = 0.99 * float(r["l_align"]) + 0.01 * sum(float(r[k]) for k in terms)
    worst = max(worst, abs(loss - parts) / max(abs(loss), 1e-9))
    print(f"step {r['step']}: loss {loss:.6f}, 0.01 x SIGReg terms + 0.99 x l_align {parts:.6f}")
print(f"WORST {worst:.2e} over {len(data)} rows")
PY
)
log "5. $TAG: $(paste -sd'|' <<< "$sum")"
w=$(sed -n 's/^WORST \([^ ]*\) over \([0-9]*\) rows$/\1 \2/p' <<< "$sum")
python3 -c "import sys; w, n = float(sys.argv[1]), int(sys.argv[2]); sys.exit(0 if n >= 3 and w < 1e-4 else 1)" $w || fail "$TAG: loss is not 0.01 x the SIGReg terms + 0.99 x l_align: $(paste -sd'|' <<< "$sum")"
log "5. $TAG: the first lines: $(paste -sd'|' "$C" | cut -c1-1800)"
ev "TRAINER RESUME ($TAG) on $NAME GPU $GPU: PID $pid; $RES; new CSV $(grep -m 1 '^CSV ' "$C" | cut -c5-) from step $first; loss = 0.01 x the SIGReg terms + 0.99 x l_align (its first 5 rows: max relative gap $(cut -d' ' -f1 <<< "$w"))"
# 6. the puller
(cd "$W" && setsid -f nohup bash pull8.sh $TAG >> "$L/pull_$TAG.log" 2>&1 < /dev/null)
log "6. the puller of $TAG (logs/pull_$TAG.log)"
log "end"
