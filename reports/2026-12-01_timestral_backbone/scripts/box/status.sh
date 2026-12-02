#!/bin/bash
# One line of status of a run of cf#513 (for the waits of the runner).
#   bash status.sh [<run>, default timestral_query_align]
RUN="${1:-timestral_query_align}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
timeout 60 ssh -n -p 44377 $O root@180.189.55.38 'cd /workspace/cf513/'"$RUN"'; L=logs
t=$(grep -E "^\[ *[0-9]+\]" $L/train.log | tail -n 1 | grep -o -E "^\[ *[0-9]+\]|[0-9.]+ steps/s" | paste -sd" ")
h=""; for f in $(ls $L/head_*.log 2>/dev/null); do h="$h $(basename $f .log | cut -c6-):$(grep -E "^\[ *[0-9]+\]" $f | tail -n 1 | grep -o -E "^\[ *[0-9]+\]|[0-9.]+ steps/s" | tr -d "[] " | paste -sd@)"; done
s=$(tail -n 1 $L/score_loop.log | cut -c1-90)
echo "$(date -u +%H:%M) train $t | heads$h | nan $(grep -c -i -E "\bnan\b" $L/train.log) hubfail $(cat $L/train.log $L/head_*.log 2>/dev/null | grep -c "failed, try") tb $(cat $L/*.log | grep -c Traceback) | gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr -d " ") | mem avail $(free -g | awk "/Mem/{print \$7}")G | thr $(grep nr_throttled /sys/fs/cgroup/cpu.stat | cut -d" " -f2) | $s"'
