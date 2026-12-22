#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): check 3 of the brief for one run on one GPU of cf-513as: sphere_gpu_check.py with the
# FLAGS and the CODE of run.env of the run folder (box_train/<run>), the first batch of the run. HUB=1: the first batch from the Hub
# stream (the same rows as the local copy: check_local_copy.py --sha256), so the check runs before the end of the copy. The log goes to
# logs/sphere_check_<run>.log, and one event line CHECK 3 PASS or CHECK 3 FAIL.
#   [HUB=1] setsid -f nohup bash check3_as.sh <run> <GPU> >> logs/check3_as.log 2>&1 < /dev/null
RUN=${1:?}; G=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; L=$W/logs; B=root@71.185.123.229; P=40696
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env")
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$CF/box_train/$RUN/run.env")
hub=""; [ "${HUB:-0}" = 1 ] && hub="--hub"
echo "$(date -u +%FT%TZ) check3 $RUN on GPU $G: code $CODE, hub '${hub}', allocator '${ALLOC}'"
timeout 60 ssh -n $O -p $P $B "mkdir -p /workspace/cf513/checks" && scp -q $O -P $P "$W/sphere_gpu_check.py" $B:/workspace/cf513/checks/ || { echo "no copy"; exit 2; }
timeout 2400 ssh -n $O -p $P $B "cd /workspace/cf513/checks && export HF_TOKEN=\$(cat /root/.cf513_hf_token) HUGGING_FACE_HUB_TOKEN=\$(cat /root/.cf513_hf_token); ${ALLOC:+PYTORCH_CUDA_ALLOC_CONF=$ALLOC} CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 python3 -W ignore sphere_gpu_check.py $CODE $hub -- $FL > /workspace/logs/sphere_check_$RUN.log 2>&1"
rc=$?
scp -q $O -P $P $B:/workspace/logs/sphere_check_$RUN.log "$L/sphere_check_$RUN.log"
last=$(grep -E "^sphere_gpu_check: " "$L/sphere_check_$RUN.log" | tail -n 1 | cut -c1-300)   # the last line can be a warning of PyTorch at the exit
if [ "$rc" = 0 ] && [ "$last" = "sphere_gpu_check: PASS" ]; then echo "$(date -u +%FT%TZ) CHECK 3 PASS $RUN on cf-513as GPU $G" >> "$L/events.log"
else echo "$(date -u +%FT%TZ) CHECK 3 FAIL $RUN on cf-513as GPU $G: rc $rc, $last" >> "$L/events.log"; fi
echo "$(date -u +%FT%TZ) check3 $RUN: rc $rc, $last"
