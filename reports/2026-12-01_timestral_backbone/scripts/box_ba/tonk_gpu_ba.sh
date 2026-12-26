#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the Tonk booking of one GPU of cf-513ba: state running, the PIDs on that GPU (nvidia-smi
# of the box), and a job text. One line in tonk_bookings.txt.
#   bash tonk_gpu_ba.sh <GPU> "<job text>"
G=${1:?}; JOB=${2:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_ba
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
pids=$(timeout 30 ssh -n $O -p 33045 root@76.71.90.228 "nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader" | paste -sd' ')
k=$(grep "^cf-513ba GPU $G:" "$W/tonk_bookings.txt" | grep -o "did:key:[A-Za-z0-9]*")
cd /home/jupyter && for t in 1 2 3; do out=$(tonk assert gpu-booking "$k" --state running --pids "${pids:-none}" --job "cf#513: the ablation queue (ablation_claims/): $JOB" 2>&1); grep -q 'state: "running"' <<< "$out" && break; sleep 2; done
grep -q 'state: "running"' <<< "$out" && echo "$(date -u +%FT%TZ) Tonk GPU $G: $JOB (PIDs ${pids:-none})" | tee -a "$W/tonk_bookings.txt" || { echo "Tonk GPU $G: FAIL: $(head -n 2 <<< "$out")"; exit 2; }
