#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): gpu_tests_ax.sh of box_ax for cf-513ba (8x RTX 5090): the 3 GPU test files of
# f2c21236 on each of the 8 GPUs at the same time (each GPU gets a trainer), after the base setup (setup_ba.sh) and the code
# copy (MATCH in logs/code_<sha8>_cf-513ba.log). The pytest venv is made once, before the 8 runs. One event line for each GPU.
#   setsid -f nohup bash gpu_tests_ba.sh <sha8> >> logs/gpu_tests_ba.log 2>&1 < /dev/null
SHA8=${1:?}
W=/home/jupyter/cf_runs/cf-513/runner/box_ba; L=$W/logs; B=root@76.71.90.228; P=33045
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
until grep -q "setup_ba: end" "$L/setup_ba.log" 2> /dev/null; do grep -q "setup_ba: FAIL" "$L/setup_ba.log" && { echo "setup_ba FAIL"; exit 2; }; sleep 20; done
until grep -q "MATCH" "$L/code_${SHA8}_cf-513ba.log" 2> /dev/null; do sleep 10; done
scp -q $O -P $P "$W/gpu_tests_box.sh" $B:/workspace/gpu_tests_box.sh
timeout 600 ssh -n $O -p $P $B 'mkdir -p /workspace/logs; V=/workspace/test_venv; [ -x $V/bin/pytest ] || { python3 -m venv --system-site-packages $V && PIP_UPLOADED_PRIOR_TO=P7D $V/bin/pip install -q pytest==9.0.1; }; $V/bin/pytest --version' 2>&1 | tail -n 2
for G in 0 1 2 3 4 5 6 7; do
  ( timeout 2400 ssh -n $O -p $P $B "cd /workspace && C=/workspace/cf513/code_$SHA8 CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash gpu_tests_box.sh > /workspace/logs/gpu_tests_${SHA8}_gpu$G.log 2>&1"
    scp -q $O -P $P $B:/workspace/logs/gpu_tests_${SHA8}_gpu$G.log "$L/gpu_tests_${SHA8}_gpu${G}_cf-513ba.log"
    counts=$(awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print f ": " $0}' "$L/gpu_tests_${SHA8}_gpu${G}_cf-513ba.log" | sed -E 's/, [0-9]+ warnings?//; s/ in [0-9.]+s.*//' | paste -sd';')
    echo "$(date -u +%FT%TZ) GPU TESTS $SHA8 on cf-513ba GPU $G: $counts" >> "$L/events.log"
    echo "$(date -u +%FT%TZ) gpu_tests_ba GPU $G: $counts" ) &
done
wait
