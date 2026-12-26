#!/bin/bash
# cf#528 run 3c (fetch_box_logs3b.sh of run 3b): the setup logs of run 3c on cf-528d (/workspace/logs: check_local_copy, the
# GPU tests, the speed check; the train.py logs of the speed check, /workspace/smoke3c/*.log; and the log of handoff_gpu1.sh) to
# /home/jupyter/cf_runs/cf-528/box_logs3c/ on elisa, with the md5 of each file on both sides (md5_check_box_logs.txt). A new
# call copies the files again. The copy logs of the data are those of run 3b (box_logs3b).
#   bash fetch_box_logs3c.sh
set -uo pipefail
B=root@91.226.144.238; P=40322; D=/home/jupyter/cf_runs/cf-528/box_logs3c
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/smoke3c"
FILES="check_local_copy.log gpu_tests_c9239c99_gpu0.log speed_synth3c.log"
timeout 300 rsync -a -e "ssh -p $P $O" $(for f in $FILES; do printf '%s ' "$B:/workspace/logs/$f"; done) "$D/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/smoke3c/" "$D/smoke3c/" < /dev/null || echo "rsync smoke3c rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" "$B:/workspace/runner3c/handoff_gpu1.log" "$D/" < /dev/null || echo "rsync handoff rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace/logs && md5sum $FILES; cd /workspace/smoke3c && md5sum *.log | sed 's#  #  smoke3c/#'; cd /workspace/runner3c && md5sum handoff_gpu1.log")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs, /workspace/smoke3c/*.log, handoff_gpu1.log)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
