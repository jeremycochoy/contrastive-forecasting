#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): gpu_tests_az.sh of box_aw for cf-513az, on the 8 GPUs. From: gpu_tests_av.sh of box_av for cf-513az: the 3 GPU test files of
# f2c21236 on GPU 0 and GPU 1 of cf-513az at the same time (each GPU gets a trainer), after the base setup (setup_az.sh)
# and the code copy (MATCH in logs/code_<sha8>_cf-513az.log). The pytest venv is made once, before the 2 runs.
# One event line for each GPU with the counts.
#   setsid -f nohup bash gpu_tests_az.sh <sha8> >> logs/gpu_tests_az.log 2>&1 < /dev/null
SHA8=${1:?}
W=/home/jupyter/cf_runs/cf-513/runner/box_az; L=$W/logs; B=root@173.33.226.238; P=22789
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_az: end" "$L/setup_az.log" 2> /dev/null; do grep -q "setup_az: FAIL" "$L/setup_az.log" && { echo "setup_az FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513az.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box.sh" $B:/workspace/gpu_tests_box.sh
timeout 600 ssh -n $O -p $P $B 'mkdir -p /workspace/logs; V=/workspace/test_venv; [ -x $V/bin/pytest ] || { python3 -m venv --system-site-packages $V && PIP_UPLOADED_PRIOR_TO=P7D $V/bin/pip install -q pytest==9.0.1; }; $V/bin/pytest --version' 2>&1 | tail -n 2
for G in 0 1 2 3 4 5 6 7; do
  ( timeout 1800 ssh -n $O -p $P $B "cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box.sh > /workspace/logs/gpu_tests_${SHA8}_gpu$G.log 2>&1"
    scp -q $O -P $P $B:/workspace/logs/gpu_tests_${SHA8}_gpu$G.log "$L/gpu_tests_${SHA8}_gpu${G}_cf-513az.log"
    counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_gpu${G}_cf-513az.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
    echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513az GPU $G: $counts" >> "$L/events.log"
    echo "$(date -u +%FT%TZ) gpu_tests_az GPU $G: $counts" ) &
done
wait
