#!/bin/bash
# cf#513, 2026-12-16: runs on the box beside the first steps of a trainer. nvidia-smi of one GPU each second
# (logs/first_gpu.csv: time, GPU use, memory used, memory total), the line count of the losses CSV each 5 s
# (logs/first_rows.tsv: "<unix time> <lines>") and the CPU use of the trainer each 5 s (logs/first_cpu.tsv), until the
# CSV has ROWS lines or 1 h passes.
#   bash train_sampler.sh <run folder> <losses CSV> <GPU> [ROWS=1200] [MAX=3600 s]
R=$1; CSV=$2; GPU=$3; ROWS=${4:-1200}; MAX=${5:-3600}
cd "$R/logs" || exit 2
nohup setsid nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
  > first_gpu.csv 2>&1 < /dev/null &
smi=$!
end=$(( $(date +%s) + MAX ))
while [ "$(date +%s)" -lt "$end" ]; do
  n=$(wc -l < "$CSV" 2> /dev/null || echo 0)
  echo "$(date +%s) $n" >> first_rows.tsv
  p=$(cat "$R/trainer.pid" 2> /dev/null); [ -n "$p" ] && echo "$(date +%s) $(ps -o %cpu= -p "$p" 2> /dev/null | tr -d ' ')" >> first_cpu.tsv
  [ "$n" -ge "$ROWS" ] && break
  sleep 5
done
kill "$smi"
echo "$(date -u +%FT%TZ) train_sampler: end at $(wc -l < "$CSV" 2> /dev/null) lines of the CSV"
