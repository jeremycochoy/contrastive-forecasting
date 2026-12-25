#!/bin/bash
# cf#528 4 runs (fetch_box_logs3c.sh of run 3c): the logs of cf-528e outside the run folders to elisa, with the md5 of each file on
# both sides (logs/box/md5_check_box_logs.txt): /workspace/logs/*.log (the copy, the copy check, the GPU tests) and the files of
# the queue /workspace/runner4/ (jobs4.log, events.log, net_check.log, gpu<g>.history, gpu<g>.last, jobs4.json). A new call
# copies the files again.
#   bash fetch_box_logs4.sh
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=${BOX:-root@76.71.90.228}; P=${BOX_PORT:-40325}; D=${FETCH_D:-$W/logs/box}   # cf-528f, cf-528g: FETCH_D=logs/<box>/box (logs/box holds cf-528e)
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/logs" "$D/runner4"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/logs/" "$D/logs/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.history' --include='*.last' --include='jobs4.json' --exclude='*' \
  "$B:/workspace/runner4/" "$D/runner4/" < /dev/null || echo "rsync runner4 rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace && md5sum logs/*.log runner4/*.log runner4/*.history runner4/*.last runner4/jobs4.json 2> /dev/null")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs/*.log, /workspace/runner4/)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
