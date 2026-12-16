#!/bin/bash
# cf#513, 2026-12-16: a liveness probe of cf-513aj for the runner (each wake): the trainer of Task B (PID, last log line),
# the head of GPU 1 (last log line), the scores, the 2 GPUs, the credit, the last events.
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
H=/workspace/cf513; B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
echo "$(date -u +%FT%TZ) probe"
timeout 60 ssh -n $O -p 41198 root@154.7.90.1 "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd'|';
  echo \"trainer: \$(pgrep -f 'python3 .*/[t]rain[.]py ' | head -n 1) \$(grep -E '^\[ *[0-9]+\]' $H/$B/logs/train.log | tail -n 1 | cut -c1-90)\";
  for f in \$(ls -t $H/$P2/logs/head_*k.log $H/$B/logs/head_*k.log 2> /dev/null | head -n 1); do echo \"head: \$f: \$(grep -E '^\[ *[0-9]+\]' \$f | tail -n 1 | cut -c1-80)\"; done;
  echo \"heads: \$(pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true), scores: \$(pgrep -c -f 'python3 .*/[s]core[.]py ' || true)\";
  echo \"supervise: \$(tail -n 1 $H/$B/logs/supervise.log | cut -c1-120)\"; df -h /workspace | tail -n 1 | awk '{print \"disk used \" \$3 \" of \" \$2}'" 2>&1
echo "credit: $(timeout 60 vastrun-balance 2>&1 | head -n 1)"
echo "last events:"; tail -n 3 /home/jupyter/cf_runs/cf-513/scratch_b256/logs/events.log
