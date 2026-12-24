#!/bin/bash
# cf#513, 2026-12-17 (run_w32k_red_brief.md): the 3 GPU test files of c74fa6a4 on GPU 1 of cf-513ap, after the base setup
# (setup_ap.sh: the packages of the run), during the copy (both GPUs idle). One event line with the counts.
#   setsid -f nohup bash gpu_tests_ap.sh >> logs/gpu_tests_ap.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/w32k_p16; L=$W/logs; B=root@71.185.123.229; P=40653
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_ap: end" "$L/setup_ap.log" 2> /dev/null; do grep -q "setup_ap: FAIL" "$L/setup_ap.log" && { echo "setup_ap FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_c74fa6a4_cf-513ap.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box_c74fa6a4.sh" $B:/workspace/gpu_tests_box_c74fa6a4.sh
timeout 1200 ssh -n $O -p $P $B "cd /workspace && CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box_c74fa6a4.sh > /workspace/logs/gpu_tests_c74fa6a4.log 2>&1"
scp -q $O -P $P $B:/workspace/logs/gpu_tests_c74fa6a4.log "$L/gpu_tests_c74fa6a4_cf-513ap.log"
counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_c74fa6a4_cf-513ap.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
echo "$(date -u +%FT%TZ) GPU TESTS c74fa6a4 on cf-513ap GPU 1 (during the copy): $counts" >> "$L/events.log"
echo "$(date -u +%FT%TZ) gpu_tests_ap: $counts"
