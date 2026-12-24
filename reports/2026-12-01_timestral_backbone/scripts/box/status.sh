#!/bin/bash
# One line of status of a run of cf#513 (for the waits of the runner): the box label, the last training
# line, the last line of each head log, the NaN, failed range read and Traceback counts, the GPU, the
# free memory, the CPU throttling and the last line of the score loop. The ssh target of the run is the
# last line of the run in $CF/boxes.tsv that does not start with '#' (start_run.sh writes it).
#   bash status.sh <run>
RUN="${1:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
read -r label target < <(awk -F'\t' -v r="$RUN" '$1 !~ /^#/ && $3 == r {l = $1; t = $2} END {print l, t}' "$CF/boxes.tsv")
[ -n "$target" ] || { echo "$RUN: no box in $CF/boxes.tsv"; exit 2; }
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
timeout 60 ssh -n $O $target 'cd '"$H/$RUN"'; L=logs
t=$(grep -E "^\[ *[0-9]+\]" $L/train.log | tail -n 1 | grep -o -E "^\[ *[0-9]+\]|[0-9.]+ steps/s" | paste -sd" ")
h=""; for f in $(ls $L/head_*.log 2>/dev/null); do h="$h $(basename $f .log | cut -c6-):$(grep -E "^\[ *[0-9]+\]" $f | tail -n 1 | grep -o -E "^\[ *[0-9]+\]|[0-9.]+ steps/s" | tr -d "[] " | paste -sd@)"; done
s=$(tail -n 1 $L/score_loop.log 2>/dev/null | cut -c1-90)
echo "'"$label"' $(date -u +%H:%M) train $t | heads$h | nan $(grep -c -i -E "\bnan\b" $L/train.log) hubfail $(cat $L/train.log $L/head_*.log 2>/dev/null | grep -c "failed, try") tb $(cat $L/*.log | grep -c Traceback) | gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr -d " ") | mem avail $(free -g | awk "/Mem/{print \$7}")G | thr $(grep nr_throttled /sys/fs/cgroup/cpu.stat | cut -d" " -f2) | $s"'
