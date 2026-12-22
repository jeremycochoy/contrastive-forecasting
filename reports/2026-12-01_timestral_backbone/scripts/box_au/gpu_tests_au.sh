#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): gpu_tests_au.sh of box_at for the box cf-513au (vast 67185863, 2x RTX 5090). Only the box,
# the label and the folder change. The text of gpu_tests_au.sh:
# (cf-513at) cf#513, 2026-12-21 (run_box_at_heads_brief.md): gpu_tests_as.sh of box_as for cf-513au, only the box, the label and the folder change. The text of gpu_tests_as.sh: gpu_tests_ar.sh of box_ar for cf-513as: the 3 GPU test files of the sphere commit
# on GPU G of cf-513au (default 1), after the base setup (setup_au.sh) and the code copy (MATCH in logs/code_<sha8>_cf-513au.log).
# One event line with the counts.
#   setsid -f nohup bash gpu_tests_au.sh <sha8> [G] >> logs/gpu_tests_au.log 2>&1 < /dev/null
SHA8=${1:?}; G=${2:-1}
W=/home/jupyter/cf_runs/cf-513/runner/box_au; L=$W/logs; B=root@159.48.242.3; P=51656
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_au: end" "$L/setup_au.log" 2> /dev/null; do grep -q "setup_au: FAIL" "$L/setup_au.log" && { echo "setup_au FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513au.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box.sh" $B:/workspace/gpu_tests_box.sh
timeout 1800 ssh -n $O -p $P $B "cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box.sh > /workspace/logs/gpu_tests_$SHA8.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_$SHA8.log "$L/gpu_tests_${SHA8}_cf-513au.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513au.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513au GPU $G: $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_au: $counts"
