#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC): gpu_tests_bk.sh for cf-513bm (the new box of the trainer and the scores): the GPU tests of the commit
# (gpu_tests_box_bk.sh) on GPU G of cf-513bm (default 1), after setup_bm.sh and the code copy (MATCH). One event line with the counts
# and the exit codes of pytest.
#   setsid -f nohup bash gpu_tests_bk.sh <sha8> [G] >> logs/gpu_tests_bk.log 2>&1 < /dev/null
SHA8=${1:?}; G=${2:-1}
W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; B=root@199.126.134.31; P=46920
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_bm: end" "$L/setup_bm.log" 2> /dev/null; do grep -q "setup_bm: FAIL" "$L/setup_bm.log" && { echo "setup_bm FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513bm.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box_bk.sh" $B:/workspace/gpu_tests_box_bk.sh
timeout 3600 ssh -n $O -p $P $B "mkdir -p /workspace/logs && cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box_bk.sh > /workspace/logs/gpu_tests_$SHA8.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_$SHA8.log "$L/gpu_tests_${SHA8}_cf-513bm.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513bm.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
rcs=$(grep -o -E "end tests/[a-z_]+\.py: rc [0-9]+" "$L/gpu_tests_${SHA8}_cf-513bm.log" | sed -E 's/end tests\///' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513bm GPU $G: $counts (pytest exit codes: $rcs)" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_bm: $counts ($rcs)"
