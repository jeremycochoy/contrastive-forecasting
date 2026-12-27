#!/bin/bash
# cf#528 run 3b (fetch_box_logs3.sh of run 3): the setup logs of run 3b on cf-528d (/workspace/logs: the 3 copy logs,
# check_local_copy, the GPU tests, the speed check; and the train.py logs of the speed check, /workspace/smoke3b/*.log) to
# /home/jupyter/cf_runs/cf-528/box_logs3b/ on elisa, with the md5 of each file on both sides (md5_check_box_logs.txt). A new
# call copies the files again.
#   bash fetch_box_logs3b.sh
set -uo pipefail
B=root@91.226.144.238; P=40322; D=/home/jupyter/cf_runs/cf-528/box_logs3b
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/smoke3b"
FILES="copy_gift.log copy_gift_part_a.log copy_gift_part_b.log check_local_copy.log gpu_tests_33e5df3d_gpu0.log gpu_tests_33e5df3d_gpu1.log speed_synth3b.log"
timeout 300 rsync -a -e "ssh -p $P $O" $(for f in $FILES; do printf '%s ' "$B:/workspace/logs/$f"; done) "$D/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/smoke3b/" "$D/smoke3b/" < /dev/null || echo "rsync smoke3b rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace/logs && md5sum $FILES; cd /workspace/smoke3b && md5sum *.log | sed 's#  #  smoke3b/#'")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs, /workspace/smoke3b/*.log)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
