#!/bin/bash
# cf#513, 2026-12-18 (run_w32k_p32fb_brief.md): the 3 GPU test files of e2c14843 on GPU 1 of cf-513aq, after the base setup
# (setup_aq.sh: the packages of the run) and the code copy (MATCH). One event line with the counts.
#   setsid -f nohup bash gpu_tests_aq.sh >> logs/gpu_tests_aq.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/w32k_fb32; L=$W/logs; B=root@207.32.164.220; P=41549
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_aq: end" "$L/setup_aq.log" 2> /dev/null; do grep -q "setup_aq: FAIL" "$L/setup_aq.log" && { echo "setup_aq FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_e2c14843_cf-513aq.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box_e2c14843.sh" $B:/workspace/gpu_tests_box_e2c14843.sh
timeout 1200 ssh -n $O -p $P $B "cd /workspace && CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box_e2c14843.sh > /workspace/logs/gpu_tests_e2c14843.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_e2c14843.log "$L/gpu_tests_e2c14843_cf-513aq.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_e2c14843_cf-513aq.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS e2c14843 on cf-513aq GPU 1: $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_aq: $counts"
