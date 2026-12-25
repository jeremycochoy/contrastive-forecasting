#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 03:38 UTC): the move of the trainer of [L9-Fixed] from cf-513bk to cf-513bm at its
# 35k save, with the same FLAGS and --resume of that save. In order:
#   1. wait for the stop on cf-513bk (stop_at.sh with STOP_K=35: the stop file and SIGTERM to the trainer PID right after its 35k save);
#   2. the 35k pair in S3 (s3_box_copy.py copy from cf-513bk, the arguments of the puller), the record names both files;
#   3. the run folder box_train/<run> to cf-513bm (md5 of the tree on both sides) and setup_done_<run>;
#   4. the 35k pair from S3 to checkpoints/ of cf-513bm (s3_box_copy.py seed --step 35, the ETag of S3 checked on the box), and the md5 of
#      both files on cf-513bk and on cf-513bm;
#   5. the GPU tests of cf-513bm passed (the event GPU TESTS of cf-513bm, each pytest exit code 0);
#   6. check_resume_av.py on the CPU of cf-513bm (train.check_resume, check_resume_mup, the strict load of the weights and of the AdamW
#      state, the attention scale, the muP record of the model of the command, the new stream position);
#   7. GPU 0 of cf-513bm is free; supervise.sh (it resumes from the newest whole save: the 35k pair), stop_at.sh (130k), oom_guard.sh; the
#      elisa puller of cf-513bm (its own stop file); train_sampler.sh on GPU 0; the trainer PID on GPU 0 with the allocator of run.env;
#   8. the first lines and the first steps of the resume (first_steps.py at 700 rows of the CSV of the resume): the event RESUME START.
# A failure writes the event RESUME ABORT and ends the script (the trainer of cf-513bk stays stopped: tell the orchestrator).
#   setsid -f nohup bash resume_bm.sh >> logs/resume_bm.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN; D=$CF/box_train/$RUN
BK=root@122.117.118.68; PK=39007; BM=root@199.126.134.31; PM=46920; ID=67859902; LABEL=cf-513bm; G=0
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xk() { timeout "${T:-120}" ssh -n $O -p "$PK" "$BK" "$@"; }
xm() { timeout "${T:-120}" ssh -n $O -p "$PM" "$BM" "$@"; }
log() { echo "$(date -u +%FT%TZ) resume_bm: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "RESUME ABORT $RUN: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
REC=$CF/$RUN/s3_box_record.tsv; S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,80,130 --every-save --folder checkpoints"
# 1. the stop on cf-513bk
log "1. wait for the stop of the trainer of cf-513bk after its 35k save"
end=$(( $(date +%s) + 4 * 3600 ))
until xk "grep -q 'stop_at: end' $R/logs/stop_at_35k.log && grep -q 'stop file, end' $R/logs/supervise.log" 2> /dev/null; do
  [ "$(date +%s)" -lt "$end" ] || fail "no stop of the trainer of cf-513bk after 4 h"
  sleep 30
done
log "the stop on cf-513bk: $(xk "grep -E 'load|SIGKILL' $R/logs/stop_at_35k.log | tail -n 2" | paste -sd'|' | cut -c1-300); $(xk "tail -n 2 $R/logs/supervise.log" | paste -sd'|' | cut -c1-200)"
xk "pid=\$(cat $R/trainer.pid); kill -0 \$pid 2> /dev/null && echo alive; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l" | grep -q alive && fail "the trainer of cf-513bk still runs"
ev "TRAINER STOP $RUN on cf-513bk right after its 35k save: $(xk "grep -E 'load' $R/logs/stop_at_35k.log | tail -n 1" | cut -c22-200)"
# 2. the 35k pair in S3
for t in 1 2 3 4 5 6; do
  grep -q -E "/ckpt/${RUN}_35k\.pth$" "$REC" && grep -q -E "/ckpt/${RUN}_35k_optimizer\.pth$" "$REC" && break
  T=1200 timeout 1300 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" copy "$RUN" "$BK" "$PK" --stops "$(seq -s ' ' 5 5 130)" --box-h "$H" --record "$REC" $S3_ARGS 2>&1 | tail -n 3
  sleep 30
done
grep -q -E "/ckpt/${RUN}_35k\.pth$" "$REC" && grep -q -E "/ckpt/${RUN}_35k_optimizer\.pth$" "$REC" || fail "the 35k pair is not in S3"
log "2. the 35k pair is in S3 (the record of the puller)"
# 3. the run folder on cf-513bm
xm "[ ! -e $R/checkpoints ] || [ -z \"\$(ls $R/checkpoints/*.pth 2> /dev/null)\" ]" || fail "cf-513bm holds a .pth file of the run"
timeout 600 rsync -a -e "ssh -p $PM $O" "$D/" "$BM:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$D" && bash -c "$SUMS"); b=$(xm "cd $R && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$R md5 MISMATCH elisa $a cf-513bm $b"
xm "mkdir -p $R/checkpoints $R/logs && echo 'run $RUN code code_756450d0 756450d0d7c3f7b298b17668b1a73a28f791cdfd $(date -u +%FT%TZ) (resume_bm.sh: the move from cf-513bk at 35k)' > $H/setup_done_$RUN" || fail "no setup_done"
log "3. the run folder on cf-513bm: md5 match $a"
# 4. the 35k pair on cf-513bm, and the md5 on both boxes
T=1800 timeout 1900 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" seed "$RUN" "$BM" "$PM" --box-h "$H" --card cf-513 --folder checkpoints --step 35 > "$L/seed_bm.log" 2>&1 || fail "seed: $(tail -n 2 "$L/seed_bm.log" | paste -sd'|')"
log "4. seed: $(tail -n 1 "$L/seed_bm.log" | cut -c1-250)"
for f in ${RUN}_35k.pth ${RUN}_35k_optimizer.pth; do
  m1=$(xk "md5sum < $R/checkpoints/$f | cut -c1-32"); m2=$(T=300 xm "md5sum < $R/checkpoints/$f | cut -c1-32")
  [ -n "$m1" ] && [ "$m1" = "$m2" ] || fail "md5 of $f: cf-513bk $m1, cf-513bm $m2"
  log "md5 of $f: cf-513bk $m1 = cf-513bm $m2"
done
# 5. the GPU tests of cf-513bm
until gt=$(grep "GPU TESTS 756450d0 on cf-513bm" "$L/events.log" | tail -n 1); [ -n "$gt" ]; do sleep 20; done
grep -q -E "rc [1-9]" <<< "$gt" && fail "the GPU tests of cf-513bm did not pass: $gt"
log "5. ${gt#* }"
# 6. the resume check on the CPU of cf-513bm
scp -q -P "$PM" $O "$W/check_resume_av.py" "$BM:$R/check_resume_av.py" || fail "no copy of check_resume_av.py"
T=900 xm "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 check_resume_av.py \$CODE checkpoints/${RUN}_35k.pth -- \$FLAGS" > "$L/check_resume_bm.txt" 2>&1
[ "$(tail -n 1 "$L/check_resume_bm.txt")" = PASS ] || fail "check_resume_av.py: $(tail -n 3 "$L/check_resume_bm.txt" | paste -sd'|' | cut -c1-300)"
log "6. check_resume_av.py PASS: $(grep -E 'muP arguments|attention scale|stream position' "$L/check_resume_bm.txt" | paste -sd'|' | cut -c1-400)"
# 7. the start on cf-513bm
used=$(xm "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G of cf-513bm is not free: $used"
got=$(xm "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$TRAIN_LOOKAHEAD|\$CODE|\$TRAIN_ALLOC_CONF|\$HF_TOKEN_FILE\"")
[ "$got" = "0|4|/workspace/cf513/code_756450d0|expandable_segments:True|/root/.cf513_hf_token2" ] || fail "run.env on cf-513bm: $got"
xm "cd $R && rm -f stop trainer.pid && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null"
sleep 3
pids=$(xm "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')
log "7. started on cf-513bm: supervise.sh, stop_at.sh and oom_guard.sh: $pids"
STOP_FILE=$CF/logs/stop_pull_${RUN}_bm STOPS="$(seq -s ' ' 5 5 130)" S3_ARGS="$S3_ARGS" MAX_HOURS=60 SLEEP=300 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$BM BOX_PORT=$PM CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}_bm.log" 2>&1 < /dev/null
log "the elisa puller of cf-513bm started (log $CF/logs/pull_${RUN}_bm.log, stop file $CF/logs/stop_pull_${RUN}_bm)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $PM $BM" "$RUN" "$pids" >> "$CF/boxes.tsv"
pid=""; for i in $(seq 1 40); do pid=$(xm "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xm "kill -0 $pid" && break; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID on cf-513bm"
sleep 20
csv=$(xm "ls -t $R/checkpoints/ | grep -E '^${RUN}_r[0-9]+_losses[.]csv\$' | head -n 1")
[ -n "$csv" ] || fail "no losses CSV of the resume"
scp -q -P "$PM" $O "$W/train_sampler.sh" "$BM:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xm "cd $R && setsid -f nohup bash train_sampler.sh $R $R/checkpoints/$csv $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
sleep 40
gpu=$(xm "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF)=' | sort | paste -sd' '; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 1" ] || fail "the trainer does not run on GPU $G with the allocator of run.env: $gpu"
log "the trainer PID $pid: $gpu; the CSV of the resume: $csv"
# 8. the first lines and the first steps of the resume
for i in $(seq 1 60); do xm "grep -q '^first batch' $R/logs/train.log" && break; sleep 15; done
xm "grep -m 1 'run.sh: python3' $R/logs/train.log | cut -c1-300; grep -m 1 ' parameters, ' $R/logs/train.log; grep -m 1 '^first batch' $R/logs/train.log; grep -m 3 -i -E 'resum|seed_position|stream position' $R/logs/train.log" > "$L/start_checks_bm_$RUN.txt"
log "the first lines: $(paste -sd'|' "$L/start_checks_bm_$RUN.txt" | cut -c1-600)"
until [ "$(xm "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  if ! xm "kill -0 $pid" && xm "true"; then
    xm "grep -q -i 'out of memory' $R/logs/train.log" && { ev "TRAINER OOM $RUN on cf-513bm GPU $G: $(xm "grep -i -m 1 'out of memory' $R/logs/train.log" | cut -c1-200)"; exit 2; }
    fail "the trainer of cf-513bm ended: $(xm "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-500)"
  fi
  sleep 30
done
F=$L/first_steps_bm_$RUN; mkdir -p "$F"
scp -q -P "$PM" $O "$BM:$R/logs/first_rows.tsv" "$BM:$R/logs/first_gpu.csv" "$BM:$R/logs/first_cpu.tsv" "$BM:$R/logs/train.log" "$F/" || fail "no copy of the samples"
python3 "$W/first_steps.py" "$F/first_rows.tsv" "$F/first_gpu.csv" "$F/first_cpu.tsv" "$F/train.log" > "$F/first_steps.txt" 2>&1
use=$(grep -o -E "^GPU use from step [0-9]+ to step [0-9]+: mean [0-9.]+" "$F/first_steps.txt" | awk '{print $NF}')
[ -n "$use" ] && echo "data wait from the GPU use: about $(python3 -c "print(f'{100 - $use:.0f}')") % of the step time (100 % minus the mean GPU use $use %)" >> "$F/first_steps.txt"
ev "RESUME START $RUN on cf-513bm GPU $G from the 35k save (code 756450d0, the same FLAGS, --resume): $(grep -E '^(rate near|rate from|GPU use|peak|data wait)' "$F/first_steps.txt" | paste -sd';')"
log "end"
