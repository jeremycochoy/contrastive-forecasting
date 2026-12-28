#!/bin/bash
# cf#528 λ=1/100: fetch_box_logs7.sh of runner7 with the queue folder /workspace/runner8 (jobs8.json) and the files of the stream
# test (/workspace/runner8/logs/*.log, the hash files /workspace/runner8/*.txt). The logs of cf-528n outside the run folder to
# elisa, with the md5 of each file on both sides (logs/box/md5_check_box_logs.txt). A new call copies the files again.
#   bash fetch_box_logs8.sh
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2; D=${FETCH_D:-$W/logs/box}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/logs" "$D/runner8/logs"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/logs/" "$D/logs/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.history' --include='*.last' --include='jobs8.json' --include='*.txt' \
  --exclude='*' "$B:/workspace/runner8/" "$D/runner8/" < /dev/null || echo "rsync runner8 rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/runner8/logs/" "$D/runner8/logs/" < /dev/null || echo "rsync runner8/logs rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace && md5sum logs/*.log runner8/*.log runner8/*.history runner8/*.last runner8/jobs8.json runner8/*.txt runner8/logs/*.log 2> /dev/null")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs/*.log, /workspace/runner8/)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
