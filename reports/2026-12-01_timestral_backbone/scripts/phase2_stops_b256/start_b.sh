#!/bin/bash
# cf#513, 2026-12-16, Task B of run_phase2_stops_brief.md: the start of timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k
# on GPU 0 of cf-513aj, right after the check of the local copy. In order:
#   1. wait for READY_cf-513aj (ready_aj.sh) and setup_done_<B> on the box (setup_aj.sh);
#   2. no train.py on the box, and GPU 0 free;
#   3. start_trainer_only.sh (ALLOW_HEADS=1: the heads of GPU 1 may run; KEEP 10,20,40,60,80; the saves 5 to 80): supervise.sh
#      and stop_at.sh on the box, the elisa puller (each save to S3 with md5 = ETag);
#   4. train_sampler.sh on GPU 0 (nvidia-smi each second, the rows of the losses CSV each 5 s, the CPU use of the trainer);
#   5. the trainer must run on GPU 0 (CUDA_VISIBLE_DEVICES=0 in its environment, its PID in nvidia-smi of GPU 0);
#   6. at 700 rows of the CSV: first_steps.py (the rate near step 300, the GPU use as the measure of the data wait, the
#      peak memory) and an event line.
# A failure prints ABORT and ends the script.
#   setsid -f nohup bash start_b.sh >> logs/start_b.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513
B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k; R=$H/$B
AJ=root@154.7.90.1; AJP=41198; ID=66187374; LABEL=cf-513aj
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$AJP" "$AJ" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_b: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "start_b ABORT: $*"; exit 2; }
log "start: wait for READY_$LABEL and setup_done_$B"
until [ -s "$L/READY_$LABEL" ] && [ "$(xa "cut -d' ' -f1-2 $H/setup_done_$B 2> /dev/null")" = "run $B" ]; do
  grep -q "ready_aj: FAIL" "$L/ready_aj.log" 2> /dev/null && fail "ready_aj.sh failed"
  grep -q "setup_aj: FAIL" "$L/setup_aj.log" 2> /dev/null && fail "setup_aj.sh failed"
  sleep 30
done
log "$(cat "$L/READY_$LABEL"); setup_done_$B: $(xa "cat $H/setup_done_$B")"
busy=$(xa "pgrep -af 'python3 .*/[t]rain[.]py ' | cut -c1-120; nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits")
[ "$(tail -n 1 <<< "$busy")" -lt 1000 ] && [ "$(wc -l <<< "$busy")" = 1 ] || fail "GPU 0 of $LABEL is not free: $(paste -sd'|' <<< "$busy")"
log "GPU 0 of $LABEL is free ($(tail -n 1 <<< "$busy") MiB used)"
xa "cd $R && source run.env && echo \"\$RUN|\$CUDA_VISIBLE_DEVICES|\$CUDA_DEVICE_ORDER|\$TRAIN_LOOKAHEAD|\$CODE\"; echo FLAGS \$(source $R/run.env && echo \$FLAGS)" | sed "s/^/$(date -u +%FT%TZ) start_b: run.env on the box: /"
BOX=$AJ BOX_PORT=$AJP RUN=$B LABEL=$LABEL ID=$ID KEEP=10,20,40,60,80 SAVES="5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80" ALLOW_HEADS=1 \
  bash "$CF/runner/start_trainer_only.sh" 2>&1 | while read -r line; do log "$line"; done
scp -q -P "$AJP" $O "$W/train_sampler.sh" "$AJ:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && mkdir -p logs && setsid -f nohup bash train_sampler.sh $R $R/checkpoints/${B}_losses.csv 0 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
log "train_sampler.sh started on GPU 0"
for i in $(seq 1 40); do
  pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15
done
[ -n "$pid" ] || fail "no trainer PID"
sleep 90
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^CUDA_VISIBLE_DEVICES='; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
log "the trainer PID $pid: $gpu (the line of CUDA_VISIBLE_DEVICES, and 1 when nvidia-smi of GPU 0 lists the PID)"
[ "$gpu" = "CUDA_VISIBLE_DEVICES=0 1" ] || log "WARNING: the GPU of the trainer is not clear: $gpu"
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  xa "kill -0 $pid" || fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-600)"
  sleep 30
done
mkdir -p "$L/first_steps_b"
scp -q -P "$AJP" $O "$AJ:$R/logs/first_rows.tsv" "$AJ:$R/logs/first_gpu.csv" "$AJ:$R/logs/first_cpu.tsv" "$AJ:$R/logs/train.log" "$L/first_steps_b/" || fail "no copy of the samples"
python3 "$W/first_steps.py" "$L/first_steps_b/first_rows.tsv" "$L/first_steps_b/first_gpu.csv" "$L/first_steps_b/first_cpu.tsv" "$L/first_steps_b/train.log" \
  | tee "$L/first_steps_b/first_steps.txt" | sed "s/^/$(date -u +%FT%TZ) start_b: /"
ev "TASK B TRAINS on $LABEL GPU 0: $(grep -E '^(rate near|GPU use|peak)' "$L/first_steps_b/first_steps.txt" | paste -sd';')"
log "end"
