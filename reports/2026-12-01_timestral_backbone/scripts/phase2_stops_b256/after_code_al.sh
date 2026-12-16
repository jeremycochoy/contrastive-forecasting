#!/bin/bash
# cf#513, 2026-12-16: start setup_al.sh and ready_al.sh after the code of cf-513al has MATCH (code_s3_parallel.py).
L=/home/jupyter/cf_runs/cf-513/scratch_b256/logs; cd /home/jupyter/cf_runs/cf-513/scratch_b256 || exit 2
until grep -q -E " MATCH|FAIL|rc [1-9]" "$L/code_3c5e53e4_cf-513al.log" 2> /dev/null; do sleep 15; done
grep -q " MATCH" "$L/code_3c5e53e4_cf-513al.log" || { echo "$(date -u +%FT%TZ) after_code_al: no MATCH: $(tail -n 1 "$L/code_3c5e53e4_cf-513al.log")"; exit 2; }
setsid -f nohup bash setup_al.sh >> "$L/setup_al.log" 2>&1 < /dev/null
setsid -f nohup bash ready_al.sh >> "$L/ready_al.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) after_code_al: setup_al.sh and ready_al.sh started"
