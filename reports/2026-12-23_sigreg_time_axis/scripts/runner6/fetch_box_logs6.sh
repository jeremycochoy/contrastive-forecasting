#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44: fetch_box_logs5.sh of runner5 with the host of box.env and the queue folder /workspace/runner6
# (jobs6.json). The text of runner5:
# cf#528 L_align 1: fetch_box_logs4.sh of runner4 for cf-528h and the queue folder /workspace/runner5. The text of runner4:
# cf#528 4 runs (fetch_box_logs3c.sh of run 3c): the logs of cf-528e outside the run folders to elisa, with the md5 of each file on
# both sides (logs/box/md5_check_box_logs.txt): /workspace/logs/*.log (the copy, the copy check, the GPU tests) and the files of
# the queue /workspace/runner5/ (jobs5.log, events.log, net_check.log, gpu<g>.history, gpu<g>.last, jobs5.json). A new call
# copies the files again.
#   bash fetch_box_logs6.sh
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2; B=${BOX:-$B}; P=${BOX_PORT:-$P}; D=${FETCH_D:-$W/logs/box}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$D/logs" "$D/runner6"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --exclude='*' "$B:/workspace/logs/" "$D/logs/" < /dev/null || echo "rsync logs rc $?"
timeout 300 rsync -a -e "ssh -p $P $O" --include='*.log' --include='*.history' --include='*.last' --include='jobs6.json' --exclude='*' \
  "$B:/workspace/runner6/" "$D/runner6/" < /dev/null || echo "rsync runner6 rc $?"
box=$(timeout 120 ssh -n $O -p "$P" "$B" "cd /workspace && md5sum logs/*.log runner6/*.log runner6/*.history runner6/*.last runner6/jobs6.json 2> /dev/null")
{ echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box (/workspace/logs/*.log, /workspace/runner6/)"
  bad=0; n=0
  while read -r m f; do
    [ -n "$f" ] || continue; n=$((n + 1))
    e=$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)
    if [ "$e" = "$m" ]; then echo "ok $m $f"; else echo "MISMATCH box $m elisa ${e:-none} $f"; bad=$((bad + 1)); fi
  done <<< "$box"
  echo "$n files, $bad mismatch"; } > "$D/md5_check_box_logs.txt"
tail -n 1 "$D/md5_check_box_logs.txt"
