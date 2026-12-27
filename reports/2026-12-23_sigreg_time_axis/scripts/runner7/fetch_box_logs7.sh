#!/bin/bash
# cf#528 λ=1/10: fetch_box_logs6.sh of runner6 with the host of box.env and the queue folder /workspace/runner7 (jobs7.json), and
# the files of the stream measurements (/workspace/runner7/logs/*.log, the hash files /workspace/runner7/*.txt, check_c/). The logs
# of cf-528j outside the run folder to elisa, with the md5 of each file on both sides (logs/box/md5_check_box_logs.txt). A new call
# copies the files again.
#   bash fetch_box_logs7.sh
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2; D=${FETCH_D:-$W/logs/box}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/logs" "$D/runner7/logs" "$D/runner7/check_c"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/logs/" "$D/logs/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.history' --include='*.last' --include='jobs7.json' --include='*.txt' \
  --exclude='*' "$B:/workspace/runner7/" "$D/runner7/" < /dev/null || echo "rsync runner7 rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/runner7/logs/" "$D/runner7/logs/" < /dev/null || echo "rsync runner7/logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.txt' --exclude='*' "$B:/workspace/runner7/check_c/" "$D/runner7/check_c/" < /dev/null || echo "rsync check_c rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace && md5sum logs/*.log runner7/*.log runner7/*.history runner7/*.last runner7/jobs7.json runner7/*.txt runner7/logs/*.log runner7/check_c/*.log runner7/check_c/*.txt 2> /dev/null")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs/*.log, /workspace/runner7/)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
