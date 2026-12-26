#!/bin/bash
# cf#513, 2026-12-23 (run_ablation_brief.md: "logs on elisa under /home"): the last copy of the box logs of cf-513ba to elisa before
# the orchestrator destroys the box. For each run folder on the box: logs/ (text logs and samplers), heads/*.done, eval/*/*/score.log and
# tries, to $CF/<run>/logs_box_cf-513ba_final/ (rsync, no checkpoint file). Also /workspace/logs (the copy, the GPU tests). It checks
# first that no GPU of the box runs a process. One line for each folder, then "end_logs_ba: end".
#   bash end_logs_ba.sh
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs; H=/workspace/cf513; B=root@76.71.90.228; P=33045
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
n=$(timeout 60 ssh -n $O -p $P $B "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l")
[ "$n" = 0 ] || { echo "end_logs_ba: $n GPU processes still run: no last copy"; exit 2; }
for r in $(timeout 60 ssh -n $O -p $P $B "cd $H && ls -d timestral_* 2> /dev/null"); do
  d=$CF/$r/logs_box_cf-513ba_final; mkdir -p "$d"
  timeout 900 rsync -a -e "ssh -p $P $O" --include='logs/***' --include='heads/' --include='heads/*.done' --include='eval/' --include='eval/*/' \
    --include='eval/*/*/' --include='eval/*/*/score.log' --include='eval/*/*/tries' --include='eval/*/*/end' --exclude='*' "$B:$H/$r/" "$d/" < /dev/null
  echo "$r: rc $? ($(find "$d" -type f | wc -l) files)"
done
mkdir -p "$L/box_workspace_logs" && timeout 300 rsync -a -e "ssh -p $P $O" "$B:/workspace/logs/" "$L/box_workspace_logs/" < /dev/null && echo "/workspace/logs: $(ls "$L/box_workspace_logs" | wc -l) files"
echo "end_logs_ba: end"
