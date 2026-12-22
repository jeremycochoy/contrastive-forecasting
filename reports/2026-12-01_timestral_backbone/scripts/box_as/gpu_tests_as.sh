#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): gpu_tests_ar.sh of box_ar for cf-513as: the 3 GPU test files of the sphere commit
# on GPU G of cf-513as (default 1), after the base setup (setup_as.sh) and the code copy (MATCH in logs/code_<sha8>_cf-513as.log).
# One event line with the counts.
#   setsid -f nohup bash gpu_tests_as.sh <sha8> [G] >> logs/gpu_tests_as.log 2>&1 < /dev/null
SHA8=${1:?}; G=${2:-1}
W=/home/jupyter/cf_runs/cf-513/runner/box_as; L=$W/logs; B=root@71.185.123.229; P=40696
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_as: end" "$L/setup_as.log" 2> /dev/null; do grep -q "setup_as: FAIL" "$L/setup_as.log" && { echo "setup_as FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513as.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box.sh" $B:/workspace/gpu_tests_box.sh
timeout 1800 ssh -n $O -p $P $B "cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box.sh > /workspace/logs/gpu_tests_$SHA8.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_$SHA8.log "$L/gpu_tests_${SHA8}_cf-513as.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513as.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513as GPU $G: $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_as: $counts"
