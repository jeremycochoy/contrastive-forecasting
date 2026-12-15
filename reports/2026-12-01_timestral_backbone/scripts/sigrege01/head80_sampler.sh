#!/bin/bash
# cf#513, 2026-12-15: runs on cf-513ah for p2_head80_ah.sh. nvidia-smi each second (logs/head80_gpu.csv) and the line
# count of the head losses CSV each 5 s (logs/head80_rows.tsv: "<unix time> <lines>"), until the head final exists or
# 8 h pass.
#   bash head80_sampler.sh <run folder> <head losses CSV> <head final>
R=$1; CSV=$2; FINAL=$3
cd "$R/logs" || exit 2
nohup setsid nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
  > head80_gpu.csv 2>&1 < /dev/null &
smi=$!
end=$(( $(date +%s) + 8 * 3600 ))
while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$FINAL" ]; do
  echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> head80_rows.tsv
  sleep 5
done
echo "$(date +%s) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> head80_rows.tsv
kill "$smi"
echo "$(date -u +%FT%TZ) head80_sampler: end ($([ -e "$FINAL" ] && echo 'the head final exists' || echo '8 h'))"
