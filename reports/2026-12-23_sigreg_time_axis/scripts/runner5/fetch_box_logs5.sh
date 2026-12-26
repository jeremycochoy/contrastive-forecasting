#!/bin/bash
# cf#528 L_align 1: fetch_box_logs4.sh of runner4 for cf-528h and the queue folder /workspace/runner5. The text of runner4:
# cf#528 4 runs (fetch_box_logs3c.sh of run 3c): the logs of cf-528e outside the run folders to elisa, with the md5 of each file on
# both sides (logs/box/md5_check_box_logs.txt): /workspace/logs/*.log (the copy, the copy check, the GPU tests) and the files of
# the queue /workspace/runner5/ (jobs5.log, events.log, net_check.log, gpu<g>.history, gpu<g>.last, jobs5.json). A new call
# copies the files again.
#   bash fetch_box_logs5.sh
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=${BOX:-root@82.141.118.45}; P=${BOX_PORT:-19259}; D=${FETCH_D:-$W/logs/box}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/logs" "$D/runner5"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/logs/" "$D/logs/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.history' --include='*.last' --include='jobs5.json' --exclude='*' \
  "$B:/workspace/runner5/" "$D/runner5/" < /dev/null || echo "rsync runner5 rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace && md5sum logs/*.log runner5/*.log runner5/*.history runner5/*.last runner5/jobs5.json 2> /dev/null")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs/*.log, /workspace/runner5/)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
