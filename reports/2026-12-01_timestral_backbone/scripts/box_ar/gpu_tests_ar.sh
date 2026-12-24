#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): gpu_tests_aq.sh of w32k_fb32 for cf-513ar: the 3 GPU test files of e2c14843 on GPU 2
# of cf-513ar, after the base setup (setup_ar.sh: the packages of the run) and the code copy (MATCH). One event line with the counts.
#   setsid -f nohup bash gpu_tests_ar.sh >> logs/gpu_tests_ar.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_ar; L=$W/logs; B=root@151.237.25.16; P=24216; G=2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_ar: end" "$L/setup_ar.log" 2> /dev/null; do grep -q "setup_ar: FAIL" "$L/setup_ar.log" && { echo "setup_ar FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_e2c14843_cf-513ar.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box_e2c14843.sh" $B:/workspace/gpu_tests_box_e2c14843.sh
timeout 1200 ssh -n $O -p $P $B "cd /workspace && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box_e2c14843.sh > /workspace/logs/gpu_tests_e2c14843.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_e2c14843.log "$L/gpu_tests_e2c14843_cf-513ar.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_e2c14843_cf-513ar.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS e2c14843 on cf-513ar GPU $G: $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_ar: $counts"
