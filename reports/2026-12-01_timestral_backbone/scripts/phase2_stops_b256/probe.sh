#!/bin/bash
# cf#513, 2026-12-16: a liveness probe for the runner (each wake): the 2 trainers with the EMA ramp on cf-513aj (last log
# line), the heads and scores on cf-513aj and cf-513ak, the GPUs, the copy of cf-513ak, the credit, the last events.
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
H=/workspace/cf513; R0=timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k; R1=timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k
echo "$(date -u +%FT%TZ) probe"
timeout 60 ssh -n $O -p 41198 root@154.7.90.1 "echo \"aj GPUs: \$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd'|')\";
  for r in $R0 $R1; do echo \"\$r: \$(grep -E '^\[ *[0-9]+\]' $H/\$r/logs/train.log | tail -n 1 | cut -c1-80)\"; done;
  echo \"aj heads: \$(pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true), scores: \$(pgrep -c -f 'python3 .*/[s]core[.]py ' || true)\"" 2>&1
timeout 60 ssh -n $O -p 55585 root@202.215.2.218 "echo \"ak GPU: \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader), heads: \$(pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true), scores: \$(pgrep -c -f 'python3 .*/[s]core[.]py ' || true); \$(tail -n 1 /workspace/logs/copy_gift.log | cut -c1-110)\"" 2>&1
echo "credit: $(timeout 60 vastrun-balance 2>&1 | head -n 1)"
echo "last events:"; tail -n 3 /home/jupyter/cf_runs/cf-513/scratch_b256/logs/events.log | cut -c1-250
