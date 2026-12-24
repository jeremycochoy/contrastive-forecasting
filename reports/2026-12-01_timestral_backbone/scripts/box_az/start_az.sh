#!/bin/bash
# cf#513, 2026-12-22: start_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): start_ar.sh of box_ar for cf-513az (8x RTX 5090): the start of one trainer of the
# ablation queue (its claim ablation_claims/<run> exists, from jobs_az.sh) after READY and the smoke tests. The changes to start_ar.sh:
#   - the box cf-513az, the folder runner/box_az; run.env from make_run_az.sh (box_train/<run>);
#   - the puller: STOPS 5 to 80, the optimizer files of the 4 stops 10 20 40 80 and of the newest save (the brief);
#   - the model line and the first batch line must equal those of the smoke test of the same row on this box (logs/smoke/<row>.log:
#     the same FLAGS, the same seed and the same local copy); check 4 of start_ar.sh (the first batch of [C] + L_rep) only as a note
#     (rows 0, 1 and 2 change the seed or the rows of a step);
#   - the event TRAINER START: the rate, the data wait (100 % minus the mean GPU use) and the peak of the first 600 steps (the brief:
#     "Measure the first 600 steps of each trainer: steps a second, data wait, peak").
# The steps of start_ar.sh (below) stay. The text of start_ar.sh:
# cf#513, 2026-12-21 (run_box_ar_brief.md): start_aq.sh of w32k_fb32 for cf-513ar (4x RTX 5090): the start of one trainer (blue on
# GPU 0, orange on GPU 1) right after the check of the local copy. The text of start_aq.sh, with these changes:
#   - the box cf-513ar; the folder runner/box_ar;
#   - oom_guard.sh in the run folder on the box: at a line "out of memory" in train.log it writes the file stop (supervise.sh
#     then starts no trainer). The brief: "If a trainer does not fit in 32 GB, stop and tell me at once. Do not change the
#     batch, the window or any flag." The event TRAINER OOM;
#   - check 4 of run_w32k_c_blue_elisa_brief.md: the first batch has the rows of the first batch of [C] + L_rep (41 target
#     rows, 12 past covariate rows, 0 padding rows of the 53 GiftEvalPretrain rows): one line in logs/start_checks_<run>.txt;
#   - the data wait of the first 600 steps: 100 % minus the mean GPU use (the measure of [C] + L_rep, first_steps_all.sh of
#     w32k_c_rep1c), in logs/first_steps_<run>/first_steps.txt and in the event TRAINER START;
#   - no PEAK ALARM line (the brief has no peak limit; a head beside a trainer only if the sum of the peaks stays under 31 GB).
# The steps of start_aq.sh, in order:
#   1. the run folder box_train/<run> to the box, md5 of the tree on both sides; the code folder of run.env on the box
#      with the md5 of the elisa snapshot; setup_done_<run>;
#   2. the GPU of the run is free (nvidia-smi -i <GPU>), and run.env gives that GPU;
#   3. supervise.sh, stop_at.sh and oom_guard.sh in the run folder, then the elisa puller pull_box_v2.sh (each save to S3,
#      md5 = ETag; the optimizer files of 10, 20, 40, 60, 80 and of the newest save; a poll each 5 min);
#   4. train_sampler.sh on the GPU; the trainer must run on the GPU (CUDA_VISIBLE_DEVICES in its environment);
#   5. the first log lines (the flags, the model line, the first batch) to logs/start_checks_<run>.txt; at 700 rows of the
#      CSV: first_steps.py (the rate near step 300, the rate and the GPU use from step ~100 to step 600, the peak memory)
#      and an event line;
#   6. at the 1k save, first_save_check.py on the box (each AdamW state finite, the L2 norm of forecast_query above 0, its
#      exp_avg_sq). At a FAIL: the file stop and SIGTERM to the trainer at once, and an event line.
# A failure prints ABORT, writes an event line and ends the script.
#   setsid -f nohup bash start_ar.sh <run> <GPU> >> logs/start_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${1:?}"; G="${2:?}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; H=/workspace/cf513; R=$H/$RUN
B=root@173.33.226.238; BP=22789; ID=67321922; LABEL=cf-513az
source "$W/lib_az.sh"; ROW=$(row_of "$RUN") || { echo "no row for $RUN"; exit 2; }
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_az $RUN: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "TRAINER START ABORT $RUN: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
C=$L/start_checks_$RUN.txt
log "start on GPU $G"
# wait for the check of the local copy (ready_ar.sh) up to 3 h, so the trainer starts right after it.
end=$(( $(date +%s) + 3 * 3600 ))
until [ -s "$L/READY_$LABEL" ]; do
  grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && fail "the check of the local copy failed (events.log)"
  [ "$(date +%s)" -lt "$end" ] || fail "no READY_$LABEL after 3 h (the check of the local copy)"
  sleep 20
done
log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
# 1. the run folder and the code
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/}
a=$(cd "$CF/$C8" && bash -c "$SUMS"); b=$(xa "cd $CODE && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$CODE md5 MISMATCH elisa $a box $b"
log "$CODE md5 match $a"
xa "[ ! -e $R ]" || fail "$R exists on the box"
cp -p "$W/oom_guard_box.sh" "$CF/box_train/$RUN/oom_guard.sh" || fail "no copy of oom_guard_box.sh"
timeout 600 rsync -a -e "ssh -p $BP $O" "$CF/box_train/$RUN/" "$B:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train/$RUN" && bash -c "$SUMS"); b=$(xa "cd $R && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$R md5 MISMATCH $a $b"
log "$R md5 match $a"
xa "echo 'run $RUN code $C8 $(git -C "$CF/$C8" rev-parse HEAD 2> /dev/null || echo "${C8#code_}") $(date -u +%FT%TZ) (start_az.sh; base of setup_az.sh, local copy of ready_az.sh, row $ROW of run_ablation_brief.md)' > $H/setup_done_$RUN" || fail "no setup_done"
# 2. the GPU
got=$(xa "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$CUDA_DEVICE_ORDER|\$TRAIN_LOOKAHEAD|\$CODE|\$TRAIN_ALLOC_CONF\"")
[ "$got" = "$G|PCI_BUS_ID||$CODE|expandable_segments:True" ] || fail "run.env on the box: $got"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G is not free: $used (MiB used, processes)"
log "GPU $G is free ($used: MiB used, processes); run.env: $got"
# 3. the trainer, the OOM guard and the puller
[ ! -e "$CF/logs/stop_pull_$RUN" ] || fail "a puller stop file exists"
xa "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null"
sleep 3
pids=$(xa "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')
log "started on the box: supervise.sh, stop_at.sh and oom_guard.sh: $pids"
STOPS="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,80 --every-save --folder checkpoints" \
  MAX_HOURS=30 SLEEP=300 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$B BOX_PORT=$BP CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $BP $B" "$RUN" "$pids" >> "$CF/boxes.tsv"
# 4. the sampler and the GPU of the trainer
scp -q -P "$BP" $O "$W/train_sampler.sh" "$B:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $R/checkpoints/${RUN}_losses.csv $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do
  pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15
done
[ -n "$pid" ] || fail "no trainer PID"
sleep 60
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF)=' | sort | paste -sd' '; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
log "the trainer PID $pid: $gpu (the environment lines, and 1 when nvidia-smi of GPU $G lists the PID)"
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 1" ] || fail "the trainer does not run on GPU $G with the allocator setting: $gpu"
# 5. the first lines and the first steps
for i in $(seq 1 40); do xa "grep -q '^first batch' $R/logs/train.log" && break; xa "grep -q -i 'out of memory' $R/logs/train.log" && break; sleep 15; done
xa "grep -m 1 'run.sh: python3' $R/logs/train.log; grep -m 1 ' parameters, ' $R/logs/train.log; grep -m 1 '^first batch' $R/logs/train.log" > "$C"
log "the first lines: $(paste -sd'|' "$C" | cut -c1-600)"
SM=$L/smoke/$ROW.log
want_model=$(grep -m 1 ' parameters, ' "$SM" | sed -E 's/.* parameters, //'); got_model=$(grep -m 1 ' parameters, ' "$C" | sed -E 's/.* parameters, //')
[ -n "$want_model" ] && [ "$got_model" = "$want_model" ] || fail "the model line is not that of the smoke test of row $ROW: '$got_model' (smoke: '$want_model')"
want_first=$(grep -m 1 '^first batch' "$SM"); got_first=$(grep -m 1 '^first batch' "$C")
[ -n "$want_first" ] && [ "$got_first" = "$want_first" ] || fail "the first batch is not that of the smoke test of row $ROW: '$got_first' (smoke: '$want_first')"
log "the model line and the first batch = those of the smoke test of row $ROW ($got_model; $got_first)"
want="first batch: 41 target rows, 12 past covariate rows, 0 padding rows of the 53 GiftEvalPretrain rows"
if grep -q -x -F "$want" "$C"; then echo "note: the first batch = the first batch of [C] + L_rep ($want)" >> "$C"
else echo "note: the first batch is not that of [C] + L_rep ($want): $got_first (row $ROW)" >> "$C"; fi
log "$(tail -n 1 "$C")"
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  if ! xa "kill -0 $pid"; then
    if xa "grep -q -i 'out of memory' $R/logs/train.log"; then
      ev "TRAINER OOM $RUN on $LABEL GPU $G: the trainer does not fit in 32 GB; the file stop is written (no new start): $(xa "grep -i -m 1 'out of memory' $R/logs/train.log" | cut -c1-240)"
      exit 2
    fi
    fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-600)"
  fi
  sleep 30
done
mkdir -p "$L/first_steps_$RUN"
scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$L/first_steps_$RUN/" || fail "no copy of the samples"
scp -q -P "$BP" $O "$B:$R/checkpoints/${RUN}_losses.csv" "$L/first_steps_$RUN/" || true
python3 "$W/first_steps.py" "$L/first_steps_$RUN/first_rows.tsv" "$L/first_steps_$RUN/first_gpu.csv" "$L/first_steps_$RUN/first_cpu.tsv" "$L/first_steps_$RUN/train.log" \
  > "$L/first_steps_$RUN/first_steps.txt" 2>&1
use=$(grep -o -E "^GPU use from step [0-9]+ to step [0-9]+: mean [0-9.]+" "$L/first_steps_$RUN/first_steps.txt" | awk '{print $NF}')
[ -n "$use" ] && echo "data wait from the GPU use: about $(python3 -c "print(f'{100 - $use:.0f}')") % of the step time (100 % minus the mean GPU use $use %)" >> "$L/first_steps_$RUN/first_steps.txt"
sed "s/^/$(date -u +%FT%TZ) start_az $RUN: /" "$L/first_steps_$RUN/first_steps.txt"
ema=$(python3 -c "
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
print(f\"ema_tau at step {r[0]['step']}: {float(r[0]['ema_tau']):.10f}, at step {r[-1]['step']}: {float(r[-1]['ema_tau']):.10f}; loss at step {r[-1]['step']}: {float(r[-1]['loss']):.4f}\")" "$L/first_steps_$RUN/${RUN}_losses.csv" 2>&1)
log "$ema"
ev "TRAINER START $RUN on $LABEL GPU $G: $(grep -E '^(rate near|rate from|GPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | paste -sd';'); $ema"
# 6. the 1k check
scp -q -P "$BP" $O "$W/first_save_check.py" "$B:$R/first_save_check.py" || fail "no copy of first_save_check.py"
for i in $(seq 1 120); do xa "ls $R/checkpoints/ | grep -q -E '^${RUN}(_r[0-9]+)?_1k_optimizer[.]pth\$'" && break; sleep 15; done
sleep 20
save=$(xa "ls $R/checkpoints/ | grep -E '^${RUN}(_r[0-9]+)?_1k_optimizer[.]pth\$' | tail -n 1"); save=${save%_optimizer.pth}
[ -n "$save" ] || fail "no 1k save after 30 min"
T=600 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 first_save_check.py \$CODE checkpoints/$save.pth checkpoints/${save}_optimizer.pth -- \$FLAGS" > "$L/first_save_check_$RUN.txt" 2>&1
log "the 1k check: $(paste -sd'|' "$L/first_save_check_$RUN.txt" | cut -c1-400)"
if [ "$(tail -n 1 "$L/first_save_check_$RUN.txt")" = PASS ]; then
  ev "FIRST SAVE CHECK PASS $RUN (1k save): $(grep -E '^(save of|forecast_query)' "$L/first_save_check_$RUN.txt" | paste -sd';')"
else
  xa "touch $R/stop; kill -TERM \$(cat $R/trainer.pid)"
  ev "FIRST SAVE CHECK FAIL $RUN (1k save): THE TRAINER IS STOPPED: $(paste -sd';' "$L/first_save_check_$RUN.txt" | cut -c1-400)"
fi
log "end"
