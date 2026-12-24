#!/bin/bash
# cf#513, 2026-12-21 (run_box_av_f_brief.md): gpu_tests_av.sh of box_as for cf-513av: the 3 GPU test files of the brief
# on GPU G of cf-513av (default 2), after the base setup (setup_as.sh) and the code copy (MATCH in logs/code_<sha8>_cf-513av.log).
# One event line with the counts.
#   setsid -f nohup bash gpu_tests_av.sh <sha8> [G] >> logs/gpu_tests_av.log 2>&1 < /dev/null
SHA8=${1:?}; G=${2:-2}
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs; B=root@70.78.140.110; P=37502
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_av: end" "$L/setup_av.log" 2> /dev/null; do grep -q "setup_av: FAIL" "$L/setup_av.log" && { echo "setup_av FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513av.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box.sh" $B:/workspace/gpu_tests_box.sh
timeout 1800 ssh -n $O -p $P $B "cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box.sh > /workspace/logs/gpu_tests_$SHA8.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_$SHA8.log "$L/gpu_tests_${SHA8}_cf-513av.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513av.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513av GPU $G: $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_av: $counts"
