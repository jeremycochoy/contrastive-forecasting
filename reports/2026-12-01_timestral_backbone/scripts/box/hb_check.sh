#!/bin/bash
# The health check of the boxes of cf#513 (hb_check.sh of #482 adapted to the clean code), on each line
# of $CF/boxes.tsv (<label> <ssh target> <run> <box PIDs>, tab-separated). For each run: the box
# PIDs, the last training line (step, steps/s), the NaN, Traceback and EMERGENCY counts, the failed
# range reads of the Hub (and the HTTP 429), the GPU, the disk, the CPU throttling of the cgroup,
# the last lines of the head follower and of the score loop, and the last line of each head log.
#   bash hb_check.sh
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
O="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
[ -s "$CF/boxes.tsv" ] || { echo "no boxes in $CF/boxes.tsv"; exit 0; }
while IFS=$'\t' read -r label target run pids; do
  [ -n "$label" ] && [ "${label:0:1}" != "#" ] || continue
  echo "## $label $run"
  timeout 60 ssh -n $O $target "R=$H/$run; L=\$R/logs
    for p in $pids; do printf '%s ' \"\$p:\$(ps -o etime= -p \$p 2>/dev/null | tr -d ' ' || true)\"; done; echo
    echo \"trainer: \$(pgrep -f -- '--run-name $run( |\$)' | head -n 1) \$(grep -E '^\[ *[0-9]+\]' \$L/train.log | tail -n 1 | cut -c1-100)\"
    echo \"nan: \$(grep -c -i -E '\bnan\b' \$L/train.log) traceback: \$(cat \$L/*.log 2>/dev/null | grep -c Traceback) emergency: \$(ls \$R/checkpoints/*EMERGENCY* 2>/dev/null | wc -l) hub fails: \$(grep -c 'failed, try' \$L/train.log) 429: \$(grep -c ' 429' \$L/train.log)\"
    echo \"gpu: \$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) disk free: \$(df -h /workspace | tail -n 1 | awk '{print \$4}') cpu: \$(grep -E 'nr_periods|nr_throttled' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')\"
    echo \"heads: \$(tail -n 1 \$L/follow_heads.log 2>/dev/null | cut -c1-140)\"
    echo \"score: \$(tail -n 1 \$L/score_loop.log 2>/dev/null | cut -c1-140)\"
    for f in \$(ls -t \$L/head_*.log 2>/dev/null | head -n 2); do echo \"  \$(basename \$f): \$(grep -E '^\[ *[0-9]+\]' \$f | tail -n 1 | cut -c1-90)\"; done
    echo \"stop_at: \$(tail -n 1 \$L/stop_at.log 2>/dev/null | cut -c1-120)\""
done < "$CF/boxes.tsv"
date -u +%T
