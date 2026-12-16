#!/bin/bash
# cf#513, 2026-12-16: the start of one run with the EMA ramp on one GPU of cf-513aj (the order of the user of about
# 11:35 UTC, through the orchestrator: 2 runs at one time, one on each GPU). start_trainer_only.sh refuses a second
# trainer on a box, so this script checks the GPU of the run only. In order:
#   1. the run folder box_train/<run> to the box, md5 of the tree on both sides; setup_done_<run> (the base of the box,
#      code_3c5e53e4 and the local copy come from setup_aj.sh and ready_aj.sh);
#   2. the GPU of the run is free (nvidia-smi -i <GPU>), and run.env gives that GPU;
#   3. supervise.sh and stop_at.sh in the run folder (run.env: CUDA_VISIBLE_DEVICES of the run), then the elisa puller
#      pull_box_v2.sh (each save to S3, md5 = ETag; the optimizer files of 10, 20, 40, 60, 80 and of the newest save);
#   4. train_sampler.sh on the GPU; the trainer must run on the GPU (CUDA_VISIBLE_DEVICES in its environment);
#   5. the first log lines (--ema-schedule ramp, the L_rep weight, the weights); at 700 rows of the CSV: first_steps.py
#      and an event line.
# A failure prints ABORT and ends the script.
#   setsid -f nohup bash start_ramp.sh <run> <GPU> >> logs/start_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${1:?}"; G="${2:?}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513; R=$H/$RUN
AJ=root@154.7.90.1; AJP=41198; ID=66187374; LABEL=cf-513aj; SHA=3c5e53e41e6759123706a47155105f66c4bee10d
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$AJP" "$AJ" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_ramp $RUN: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "start_ramp ABORT $RUN: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
log "start on GPU $G"
# 1. the run folder
xa "[ ! -e $R ]" || fail "$R exists on the box"
timeout 600 rsync -a -e "ssh -p $AJP $O" "$CF/box_train/$RUN/" "$AJ:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train/$RUN" && bash -c "$SUMS"); b=$(xa "cd $R && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$R md5 MISMATCH $a $b"
log "$R md5 match $a"
xa "echo 'run $RUN code code_3c5e53e4 $SHA $(date -u +%FT%TZ) (start_ramp.sh; base, code and local copy of setup_aj.sh and ready_aj.sh)' > $H/setup_done_$RUN" || fail "no setup_done"
# 2. the GPU
got=$(xa "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$CUDA_DEVICE_ORDER|\$TRAIN_LOOKAHEAD|\$CODE\"")
[ "$got" = "$G|PCI_BUS_ID||$H/code_3c5e53e4" ] || fail "run.env on the box: $got"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G is not free: $used (MiB used, processes)"
log "GPU $G is free ($used: MiB used, processes); run.env: $got"
# 3. the trainer and the puller
[ ! -e "$CF/logs/stop_pull_$RUN" ] || fail "a puller stop file exists"
scp -q -P "$AJP" $O "$CF/runner/query_run.sh" "$CF/runner/query_resume.sh" "$CF/runner/query_pause.sh" "$AJ:$H/" 2> /dev/null
xa "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null"
sleep 3
pids=$(xa "for p in \$(pgrep -f '^bash (supervise|stop_at)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')
log "started on the box: supervise.sh and stop_at.sh: $pids"
STOPS="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,60,80 --every-save --folder checkpoints" \
  MAX_HOURS=30 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$AJ BOX_PORT=$AJP CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $AJP $AJ" "$RUN" "$pids" >> "$CF/boxes.tsv"
# 4. the sampler and the GPU of the trainer
scp -q -P "$AJP" $O "$W/train_sampler.sh" "$AJ:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $R/checkpoints/${RUN}_losses.csv $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do
  pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15
done
[ -n "$pid" ] || fail "no trainer PID"
sleep 60
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^CUDA_VISIBLE_DEVICES='; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
log "the trainer PID $pid: $gpu (the line of CUDA_VISIBLE_DEVICES, and 1 when nvidia-smi of GPU $G lists the PID)"
[ "$gpu" = "CUDA_VISIBLE_DEVICES=$G 1" ] || fail "the trainer does not run on GPU $G: $gpu"
# 5. the first lines and the first steps
log "the first lines: $(xa "head -n 4 $R/logs/train.log" | cut -c1-400 | paste -sd'|')"
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  xa "kill -0 $pid" || fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-600)"
  sleep 30
done
mkdir -p "$L/first_steps_$RUN"
scp -q -P "$AJP" $O "$AJ:$R/logs/first_rows.tsv" "$AJ:$R/logs/first_gpu.csv" "$AJ:$R/logs/first_cpu.tsv" "$AJ:$R/logs/train.log" "$L/first_steps_$RUN/" || fail "no copy of the samples"
scp -q -P "$AJP" $O "$AJ:$R/checkpoints/${RUN}_losses.csv" "$L/first_steps_$RUN/" || true
python3 "$W/first_steps.py" "$L/first_steps_$RUN/first_rows.tsv" "$L/first_steps_$RUN/first_gpu.csv" "$L/first_steps_$RUN/first_cpu.tsv" "$L/first_steps_$RUN/train.log" \
  | tee "$L/first_steps_$RUN/first_steps.txt" | sed "s/^/$(date -u +%FT%TZ) start_ramp $RUN: /"
ema=$(python3 -c "
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
print(f\"ema_tau at step {r[0]['step']}: {float(r[0]['ema_tau']):.10f}, at step {r[-1]['step']}: {float(r[-1]['ema_tau']):.10f}; rep_w {r[-1].get('rep_w')}\")" "$L/first_steps_$RUN/${RUN}_losses.csv" 2>&1)
log "$ema"
ev "RUN TRAINS $RUN on $LABEL GPU $G: $(grep -E '^(rate near|GPU use|peak)' "$L/first_steps_$RUN/first_steps.txt" | paste -sd';'); $ema"
log "end"
