#!/bin/bash
# cf#513, 2026-12-16 (head80_sampler.sh of cf-513ah for any stop and any GPU): runs on a box beside a head. nvidia-smi
# each second (logs/head<k>_gpu.csv) and the line count of the head losses CSV each 5 s (logs/head<k>_rows.tsv:
# "<unix time> <lines>"), until the head final exists or 8 h pass. GPU: the index of the head GPU (default 0).
#   bash head_sampler.sh <run folder> <k> <head losses CSV> <head final> [<GPU>]
R=$1; K=$2; CSV=$3; FINAL=$4; GPU=${5:-0}
cd "$R/logs" || exit 2
nohup setsid nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
  > "head${K}_gpu.csv" 2>&1 < /dev/null &
smi=$!
end=$(( $(date +%s) + 8 * 3600 ))
while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$FINAL" ]; do
  echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "head${K}_rows.tsv"
  sleep 5
done
echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "head${K}_rows.tsv"
kill "$smi"
echo "$(date -u +%FT%TZ) head_sampler: ${K}k end ($([ -e "$FINAL" ] && echo 'the head final exists' || echo '8 h'))"
