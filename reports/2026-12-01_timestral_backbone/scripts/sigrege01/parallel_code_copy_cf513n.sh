#!/bin/bash
# The parts of the code folder code_3ca9ebd8 that are not on cf-513n yet, with 6 rsyncs at one time (the elisa uplink
# is shared with S3 uploads of other sessions; one rsync got about 0.15 MB/s). The rsync of setup_box.sh then finds
# these files and skips them. Its md5 check of the whole tree stays the gate.
#   setsid -f nohup bash parallel_code_copy.sh <parts file> >> logs/parallel_code_copy_cf-513n.log 2>&1 < /dev/null
cd /home/jupyter/cf_runs/cf-513/code_3ca9ebd8 || exit 2
echo "$(date -u +%FT%TZ) start: $(wc -l < "$1") parts"
xargs -P 6 -I{} timeout 3000 rsync -aR --exclude .git --exclude __pycache__ \
  -e "ssh -p 41169 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR" \
  ./{} root@207.32.164.220:/workspace/cf513/code_3ca9ebd8/ < "$1"
echo "$(date -u +%FT%TZ) end: rc $?"
