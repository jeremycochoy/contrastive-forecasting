#!/bin/bash
# cf#513, 2026-12-20: head_sampler.sh of w32k_fb32 for elisa (a head can run for days): nvidia-smi each 5 s
# (logs/head<k>_gpu.csv) and the line count of the head losses CSV each 30 s (logs/head<k>_rows.tsv: "<unix time> <lines>"),
# until the head final exists, the file STOP of the argument exists, or MAX_H hours pass. GPU: the index of the head GPU.
#   bash head_sampler.sh <run folder> <k> <head losses CSV> <head final> <GPU> [MAX_H=240]
R=$1; K=$2; CSV=$3; FINAL=$4; GPU=${5:-0}; MAX_H=${6:-240}
cd "$R/logs" || exit 2
nohup setsid nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 5 \
  >> "head${K}_gpu.csv" 2>&1 < /dev/null &
smi=$!
end=$(( $(date +%s) + MAX_H * 3600 ))
while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$FINAL" ] && [ ! -e "$R/heads/${K}k.sampler_stop" ]; do
  echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "head${K}_rows.tsv"
  sleep 30
done
echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "head${K}_rows.tsv"
kill "$smi"
echo "$(date -u +%FT%TZ) head_sampler: ${K}k end"
