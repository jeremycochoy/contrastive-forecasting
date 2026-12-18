#!/bin/bash
# cf#513, 2026-12-17: search the 2-GPU offers each 2 min (offers_2gpu.py, the checks of cf-513ah, at most 1.8 USD/h).
# It ends at the first offer that passes all checks: its last line is "PASS <row>".
W=/home/jupyter/cf_runs/cf-513/w32k_p16; L=$W/logs/search_loop.log
cd /home/jupyter/contrastive-forecasting || exit 2
while :; do
  out=$(timeout 240 /home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python $W/offers_2gpu.py 1200 1.8 0.003 2 2>&1)
  echo "$out" | grep -E "offers;" >> $L
  p=$(echo "$out" | grep -E "^ PASS" | head -n 3)
  if [ -n "$p" ]; then echo "$p" >> $L; echo "$p" | sed 's/^/PASS/'; exit 0; fi
  [ -e $W/STOP_SEARCH ] && { echo "stop file"; exit 0; }
  sleep 120
done
