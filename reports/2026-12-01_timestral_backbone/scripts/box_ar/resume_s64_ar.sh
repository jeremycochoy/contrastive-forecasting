#!/bin/bash
# cf#513, 2026-12-21: the order of the user (about 15:4x UTC, through the orchestrator): no contrastive training on elisa.
# resume_rep1c_ar.sh for [S64] with the sphere on GPU 0 of cf-513ar, beside the trainer of blue with the sphere (the compute mode
# of GPU 0 is Default; the peaks 23,836 + about 4,600 MiB stay under 31 GB): the resume from the 20k pair of the elisa trainer,
# with the FLAGS of the elisa run and --data-root /workspace/gift, to 80k. The changes against resume_rep1c_ar.sh: no check that
# GPU 0 is free, but a check of its room (the used memory + 6,000 MiB under 31,744 MiB); the rate of blue before and after the
# start (its log lines); the memory of the S64 process (nvidia-smi of the PID). The GPU use of GPU 0 counts both trainers, thus
# no data wait from it. In order:
#   1. wait for READY_cf-513ar (the check of the local copy); the code f2c21236 on the box with the md5 of elisa;
#   2. the files of box_train/<run> (make_run_rep1c_ar.sh: the trainer on GPU 2) on the box, the md5 of each file on both sides;
#   3. wait for the 25k pair on the box (copy_saves_rep1c.sh: from elisa, md5 = the S3 record); no newer save on the box;
#   4. check_resume_ar.py on the CPU of the box: train.check_resume accepts the save, the model of the command loads it;
#   5. GPU 2 is free; supervise.sh (it finds the 25k pair: run.sh <25k save>, thus train.py --resume), stop_at.sh and
#      oom_guard.sh; the elisa puller with its own stop file and log;
#   6. train_sampler.sh on GPU 2 with the new losses CSV <run>_r2_losses.csv; the lines "run.sh: ... --resume <25k save>"
#      and "resumed ... at step 25000";
#   7. at 700 rows: first_steps.py (the rate, the GPU use, the data wait, the peak), the event RESUME START (the order: the rate
#      near 3.5 steps/s);
#   8. at the first save of the resume (25k): first_save_check.py, the event RESUME SAVE CHECK.
# A failure prints ABORT, writes an event line and ends the script.
#   setsid -f nohup bash resume_s64_ar.sh >> logs/resume_s64_ar.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; R=$H/$RUN; G=0; K0=20; SHORT=S64
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
B=root@151.237.25.16; BP=24216; ID=67124392; LABEL=cf-513ar
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) resume_s64_ar: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "RESUME ABORT $SHORT on $LABEL: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
C=$L/resume_checks_$RUN.txt
end=$(( $(date +%s) + 4 * 3600 ))
until [ -s "$L/READY_$LABEL" ]; do
  grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && fail "the check of the local copy failed"
  [ "$(date +%s)" -lt "$end" ] || fail "no READY_$LABEL after 4 h"
  sleep 20
done
log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
a=$(cd "$CF/code_f2c21236" && bash -c "$SUMS"); b=$(xa "cd $H/code_f2c21236 && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "code_f2c21236 md5 MISMATCH elisa $a box $b"
log "code_f2c21236 md5 match $a"
F=$(cd "$CF/box_train/$RUN" && find . -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort | paste -sd' ')
timeout 600 rsync -a --exclude='*/' -e "ssh -p $BP $O" "$CF/box_train/$RUN/" "$B:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train/$RUN" && md5sum $F | md5sum | cut -c1-32); b=$(xa "cd $R && md5sum $F | md5sum | cut -c1-32")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "the files of $R: md5 MISMATCH elisa $a box $b"
log "the $(wc -w <<< "$F") files of $R: md5 match $a (make_run_rep1c_ar.sh: the trainer on GPU $G)"
# 3. the 25k pair
end=$(( $(date +%s) + 4 * 3600 ))
until grep -q "SAVE ON BOX $SHORT ${K0}k" "$L/events.log" 2> /dev/null; do
  grep -q "SAVE COPY FAIL $SHORT ${K0}k" "$L/events.log" 2> /dev/null && fail "the copy of the ${K0}k pair failed"
  [ "$(date +%s)" -lt "$end" ] || fail "no ${K0}k pair on the box after 4 h"
  sleep 20
done
save=$R/checkpoints/${RUN}_${K0}k.pth
newest=$(xa "ls $R/checkpoints/" | grep -E "^${RUN}(_r[0-9]+)?_[0-9]+k_optimizer\.pth$" | sed -E 's/.*_([0-9]+)k_optimizer\.pth$/\1/' | sort -n | tail -n 1)
[ "$newest" = "$K0" ] || fail "the newest save on the box is ${newest}k, not ${K0}k"
pair=$(xa "ls -l $R/checkpoints/" | grep -E "_${K0}k(_optimizer)?\.pth$" | awk '{print $5, $NF}' | paste -sd' ')
log "the ${K0}k pair on the box (the newest save there): $pair"
# 4. check_resume
scp -q -P "$BP" $O "$W/check_resume_ar.py" "$W/first_save_check.py" "$B:$R/" || fail "no copy of check_resume_ar.py"
T=900 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 check_resume_ar.py \$CODE $save -- \$FLAGS" > "$L/check_resume_$RUN.txt" 2>&1
log "check_resume: $(paste -sd'|' "$L/check_resume_$RUN.txt" | cut -c1-500)"
[ "$(tail -n 1 "$L/check_resume_$RUN.txt")" = PASS ] || fail "check_resume_ar.py: $(tail -n 3 "$L/check_resume_$RUN.txt" | paste -sd'|')"
ev "CHECK RESUME PASS $SHORT ${K0}k on $LABEL: $(grep -E '^(save |check_resume|the new stream)' "$L/check_resume_$RUN.txt" | cut -c1-200 | paste -sd';')"
# 5. the trainer
got=$(xa "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$CODE|\$TRAIN_ALLOC_CONF\"")
[ "$got" = "$G|$H/code_f2c21236|expandable_segments:True" ] || fail "run.env on the box: $got"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits")
[ "$used" -ge 0 ] 2> /dev/null && [ $(( used + 6000 )) -le 31744 ] || fail "GPU $G has no room for S64: $used MiB used (+ 6,000 above 31,744)"
log "GPU $G: $used MiB used (blue with the sphere), + 6,000 MiB for S64 stays under 31,744 MiB"
before=$(xa "grep -E '^\\[' $H/$BS/logs/train.log | tail -n 3" | sed 's/  */ /g' | paste -sd'|')
log "blue with the sphere before the start of S64: $before"
echo "$before" > "$L/blue_rate_before_s64.txt"
[ ! -e "$CF/logs/stop_pull_${RUN}_ar" ] || fail "a puller stop file exists"
xa "echo 'run $RUN code f2c21236 $(date -u +%FT%TZ) (resume_s64_ar.sh: the resume of S64 from its ${K0}k pair)' > $H/setup_done_$RUN"
xa "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null"
sleep 3
log "supervise.sh, stop_at.sh and oom_guard.sh started: $(xa "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')"
STOPS="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,60,80 --every-save --folder checkpoints" \
  MAX_HOURS=30 SLEEP=300 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$B BOX_PORT=$BP CF=$CF STOP_FILE=$CF/logs/stop_pull_${RUN}_ar \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}_ar.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}_ar.log, stop file stop_pull_${RUN}_ar)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $BP $B" "$RUN (the resume from ${K0}k)" "" >> "$CF/boxes.tsv"
# 6. the sampler, the GPU, the resume line
CSV=$R/checkpoints/${RUN}_r2_losses.csv
scp -q -P "$BP" $O "$W/train_sampler.sh" "$B:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $CSV $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15; done
[ -n "$pid" ] || fail "no trainer PID"
sleep 60
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF)=' | sort | paste -sd' '; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 1" ] || fail "the trainer does not run on GPU $G with the allocator setting: $gpu"
log "the trainer PID $pid on GPU $G: $gpu"
for i in $(seq 1 40); do xa "grep -q '^resumed ' $R/logs/train.log" && break; xa "grep -q -i 'out of memory' $R/logs/train.log" && break; sleep 15; done
xa "grep -m 1 'run.sh: python3' $R/logs/train.log; grep -m 1 ' parameters, ' $R/logs/train.log; grep -m 1 '^resumed ' $R/logs/train.log; grep -m 1 'supervise: start' $R/logs/supervise.log" > "$C"
grep -q -E "^resumed .*_${K0}k\.pth at step ${K0}000$" "$C" || fail "no line 'resumed ... _${K0}k.pth at step ${K0}000': $(paste -sd'|' "$C" | cut -c1-300)"
grep -q -E -- "--resume $R/checkpoints/${RUN}_${K0}k\.pth" "$C" || fail "run.sh has no --resume of the ${K0}k save"
log "the resume line: $(grep -m 1 '^resumed ' "$C")"
# 7. the first steps of the resume
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  if ! xa "kill -0 $pid"; then
    if xa "grep -q -i 'out of memory' $R/logs/train.log"; then
      ev "TRAINER OOM $SHORT (resume) on $LABEL GPU $G: the file stop is written (no new start): $(xa "grep -i -m 1 'out of memory' $R/logs/train.log" | cut -c1-240)"
      exit 2
    fi
    fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-400)"
  fi
  sleep 30
done
D=$L/first_steps_${RUN}_resume; mkdir -p "$D"
scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$B:$CSV" "$D/" || fail "no copy of the samples"
python3 "$W/first_steps.py" "$D/first_rows.tsv" "$D/first_gpu.csv" "$D/first_cpu.tsv" "$D/train.log" > "$D/first_steps.txt" 2>&1
echo "the GPU use and the peak above count GPU 0 with both trainers (blue with the sphere and S64)" >> "$D/first_steps.txt"
echo "the memory of the S64 process (nvidia-smi of PID $pid): $(xa "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits" | awk -F', ' -v p=$pid '$1 == p {print $2}') MiB" >> "$D/first_steps.txt"
after=$(xa "grep -E '^\\[' $H/$BS/logs/train.log | tail -n 3" | sed 's/  */ /g' | paste -sd'|')
echo "blue with the sphere before the start of S64: $before" >> "$D/first_steps.txt"
echo "blue with the sphere after 700 steps of S64: $after" >> "$D/first_steps.txt"
sed "s/^/$(date -u +%FT%TZ) resume_rep1c_ar: /" "$D/first_steps.txt"
ema=$(python3 -c "
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
print(f\"ema_tau at step {r[0]['step']}: {float(r[0]['ema_tau']):.10f}, at step {r[-1]['step']}: {float(r[-1]['ema_tau']):.10f}; rep_w {r[-1].get('rep_w')}; loss at step {r[-1]['step']}: {float(r[-1]['loss']):.4f}\")" "$D/${RUN}_r2_losses.csv" 2>&1)
log "$ema"
ev "RESUME START $SHORT from ${K0}k on $LABEL GPU $G (beside blue with the sphere): $(grep -E '^(rate near|rate from|peak|the memory of the S64|blue with)' "$D/first_steps.txt" | paste -sd';'); $ema"
# 8. the first save of the resume
for i in $(seq 1 240); do xa "ls $R/checkpoints/ | grep -q -E '^${RUN}_r[0-9]+_25k_optimizer[.]pth\$'" && break; sleep 15; done
sleep 20
s=$(xa "ls $R/checkpoints/ | grep -E '^${RUN}_r[0-9]+_25k_optimizer[.]pth\$' | tail -n 1"); s=${s%_optimizer.pth}
[ -n "$s" ] || fail "no 25k save of the resume after 60 min"
T=600 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 first_save_check.py \$CODE checkpoints/$s.pth checkpoints/${s}_optimizer.pth -- \$FLAGS" > "$L/first_save_check_${RUN}_resume.txt" 2>&1
log "the 25k check: $(paste -sd'|' "$L/first_save_check_${RUN}_resume.txt" | cut -c1-400)"
if [ "$(tail -n 1 "$L/first_save_check_${RUN}_resume.txt")" = PASS ]; then
  ev "RESUME SAVE CHECK PASS $SHORT (25k save of the resume): $(grep -E '^(save of|forecast_query)' "$L/first_save_check_${RUN}_resume.txt" | paste -sd';')"
else
  ev "RESUME SAVE CHECK FAIL $SHORT (25k save of the resume): $(paste -sd';' "$L/first_save_check_${RUN}_resume.txt" | cut -c1-400)"
fi
log "end"
