#!/bin/bash
# cf#513, 2026-12-21 (runner 2, the order of the orchestrator): nvidia-smi of elisa GPU 0 each second during the head of
# stop k (logs/head<k>_gpu1s.csv of the run folder: time, GPU use, memory used, memory total), to compare with the
# nvidia-smi peaks of the heads of run C and R32 on the 5090 (29,976 and 28,308 MiB). It ends when heads/<k>k.done exists,
# at the line "EVENT HEAD FAILED <k>k" of elisa_jobs.log, when no elisa_jobs.sh process runs, or after MAX_H hours.
# At the end it prints the peak.
#   setsid -f nohup bash head_gpu1s.sh <k> [MAX_H=12] >> logs/head_gpu1s.log 2>&1 < /dev/null
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
K=${1:?}; MAX_H=${2:-12}; OUT=$D/logs/head${K}_gpu1s.csv
nohup setsid nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
  >> "$OUT" 2>&1 < /dev/null &
smi=$!
echo "$(date -u +%FT%TZ) head_gpu1s: ${K}k start (nvidia-smi PID $smi)"
end=$(( $(date +%s) + MAX_H * 3600 ))
while [ "$(date +%s)" -lt "$end" ] && [ ! -s "$D/heads/${K}k.done" ] \
    && ! grep -q "EVENT HEAD FAILED ${K}k" "$D/logs/elisa_jobs.log" 2> /dev/null && pgrep -f "bash elisa_jobs.sh" > /dev/null; do
  sleep 10
done
kill "$smi"
echo "$(date -u +%FT%TZ) head_gpu1s: ${K}k end, peak $(awk -F', ' 'NF==4 && $3+0>m {m=$3+0} END {print m}' "$OUT") of 24564 MiB"
