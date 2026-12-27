#!/bin/bash
# cf#528 run 2: the setup logs of run 2 on cf-528b (/workspace/logs: the copy, check_local_copy, the GPU tests, the speed check; and the
# train.py logs of the speed check, /workspace/smoke2/*.log) to /home/jupyter/cf_runs/cf-528/box_logs2/ on elisa, with the md5
# of each file on both sides (md5_check_box_logs.txt). A new call copies the files again.
#   bash fetch_box_logs2.sh
set -uo pipefail
B=root@154.59.156.9; P=24973; D=/home/jupyter/cf_runs/cf-528/box_logs2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/smoke2"
# only the files of run 2 (the box keeps /workspace/logs for run 3: gpu_tests_5271b73a_*, speed_synth3.log)
FILES="copy_gift.log copy_gift_part_a.log copy_gift_part_b.log check_local_copy.log gpu_tests_0efdb47f_gpu0.log gpu_tests_0efdb47f_gpu1.log speed_synth2.log"
timeout 300 rsync -a -e "ssh -p $P $O" $(for f in $FILES; do printf '%s ' "$B:/workspace/logs/$f"; done) "$D/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/smoke2/" "$D/smoke2/" < /dev/null || echo "rsync smoke2 rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace/logs && md5sum $FILES; cd /workspace/smoke2 && md5sum *.log | sed 's#  #  smoke2/#'")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs, /workspace/smoke2/*.log)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
