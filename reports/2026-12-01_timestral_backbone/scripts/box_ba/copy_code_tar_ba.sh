#!/bin/bash
# cf#513, 2026-12-22: copy_code_tar_ax.sh of box_ax (runner [17c306]) for cf-513ba: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22: copy_code_tar_av.sh of box_av for cf-513ba: the source is the private snapshot of the cf-513av runner (runner/box_av/code_<sha8>; df669ea0: tree 72f8022e, MATCH on cf-513bc), for the heads and scores of row 10 (the orchestrator, 23:55 UTC). The text of copy_code_tar.sh:
# cf#513, 2026-12-15: copy a code snapshot of elisa ($CF/code_<sha8>, no .git, no __pycache__) to a box in one tar stream
# (rsync of 8,778 small files took 17 min to cf-513v), into /workspace/cf513/code_<sha8>.part, then the md5 of the
# tree on both sides. At MATCH the folder gets its final name. The log line "MATCH" is the check of the dispatchers.
#   BOX=root@<ip> PORT=<port> SHA8=<sha8> bash copy_code_tar.sh >> <log>
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; SHA8="${SHA8:?}"; CF=/home/jupyter/cf_runs/cf-513; C=$CF/runner/box_av/code_$SHA8; D=/workspace/cf513/code_$SHA8
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
log() { echo "$(date -u +%FT%TZ) $*"; }
log "start: the tar of code_$SHA8 to $BOX -p $PORT"
timeout 60 ssh -n $O -p "$PORT" "$BOX" "[ ! -e $D ] && rm -rf $D.part && mkdir -p $D.part" || { log "FAIL: $D exists on the box, or no ssh"; exit 2; }
tar -C "$C" --exclude=.git --exclude=__pycache__ -cf - . | timeout 1800 ssh $O -p "$PORT" "$BOX" "tar -C $D.part -xf -" || { log "FAIL: the tar stream"; exit 2; }
a=$(cd "$C" && bash -c "$SUMS"); b=$(timeout 900 ssh -n $O -p "$PORT" "$BOX" "cd $D.part && $SUMS")
[ -n "$a" ] && [ "$a" = "$b" ] || { log "FAIL: md5 of the tree: elisa $a box $b MISMATCH"; exit 2; }
timeout 60 ssh -n $O -p "$PORT" "$BOX" "mv $D.part $D" || { log "FAIL: the move to $D"; exit 2; }
log "md5 of the tree: elisa $a box $b MATCH"
