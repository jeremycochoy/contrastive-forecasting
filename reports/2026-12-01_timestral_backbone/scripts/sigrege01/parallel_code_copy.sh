#!/bin/bash
# The code folder CODE (default code_3ca9ebd8) to a new box of cf#513, with 6 rsyncs at one time (the elisa uplink is shared with S3
# uploads of other sessions; one rsync got about 0.15 MB/s on 2026-12-11). The rsync of setup_box.sh then finds these
# files and skips them. Its md5 check of the whole tree stays the gate.
#   BOX=root@<ip> PORT=<port> [CODE=code_<sha8>] setsid -f nohup bash parallel_code_copy.sh <parts file> >> <log> 2>&1 < /dev/null
BOX="${BOX:?}"; PORT="${PORT:?}"; CODE="${CODE:-code_3ca9ebd8}"
cd "/home/jupyter/cf_runs/cf-513/$CODE" || exit 2
echo "$(date -u +%FT%TZ) start: $(wc -l < "$1") parts to $BOX -p $PORT"
xargs -P 6 -I{} timeout 3000 rsync -aR --exclude .git --exclude __pycache__ \
  -e "ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR" \
  ./{} "$BOX:/workspace/cf513/$CODE/" < "$1"
echo "$(date -u +%FT%TZ) end: rc $?"
