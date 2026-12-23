#!/bin/bash
# cf#513, 2026-12-23 (the orchestrator, 04:10 UTC: "After your last job ends, send no job at once"): the end waiter of cf-513az. Each 60 s:
# the head claims of cf-513az in ablation_claims/ (<run>_<k>k), the recorded stops (logs/stops_recorded.txt) and the GPU processes of
# the box. It ends (line END) when each claim has its record and no GPU process runs on 2 polls in a row, or after MAX s (line WAIT).
#   bash end_wait_az.sh [MAX]
MAX=${1:-3000}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; t0=$(date +%s); idle=0
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
while :; do
  mine=0; open=""
  for d in "$CF"/ablation_claims/*_[0-9]*k/; do
    [ "$(cut -d' ' -f1 "$d/owner.txt" 2> /dev/null)" = cf-513az ] || continue
    n=$(basename "$d"); run=${n%_*k}; k=${n##*_}; k=${k%k}; mine=$((mine + 1))
    grep -q -x -F "$run $k" "$L/stops_recorded.txt" || open="$open ${run##*_d2z80k}_${k}k"
  done
  g=$(timeout 60 ssh -n $O -p 22789 root@173.33.226.238 "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" 2> /dev/null)
  if [ -z "$open" ] && [ "${g:-1}" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  if [ "$idle" -ge 2 ]; then echo "END $(date -u +%FT%TZ): $mine head claims, all recorded; no GPU process"; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then echo "WAIT $(date -u +%FT%TZ): $mine head claims; not recorded:${open:- none}; GPU processes ${g:-?}"; exit 0; fi
  sleep 60
done
