#!/bin/bash
# cf#513, 2026-12-17: the search for the box of R32 (the order of the orchestrator of 19:28 UTC, after the user: "Maybe look for
# non data center option? very high reliability prosumer?"): offers_nondc.py each 2 min (2 GPUs RTX 5090 or RTX PRO 6000, all
# checks, reliability 0.995 or more for a host that is not a datacenter), until 20:30 UTC (then the line "DEADLINE"). It ends at
# the first offer that passes: its last lines are "PASS <row>".
W=/home/jupyter/cf_runs/cf-513/w32k_p16; L=$W/logs/search_loop_ap3.log
cd /home/jupyter/contrastive-forecasting || exit 2
while :; do
  out=$(timeout 240 /home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python $W/offers_nondc.py 1.8 2>&1)
  echo "$out" | head -n 4 >> $L
  p=$(echo "$out" | grep -E "^ PASS" | head -n 3)
  if [ -n "$p" ]; then echo "$p" >> $L; echo "$p" | sed 's/^/PASS/'; exit 0; fi
  [ -e $W/STOP_SEARCH_AP ] && { echo "stop file"; exit 0; }
  [ "$(date -u +%H%M)" -ge 2030 ] && { echo "DEADLINE 20:30 UTC: no offer"; exit 0; }
  sleep 120
done
