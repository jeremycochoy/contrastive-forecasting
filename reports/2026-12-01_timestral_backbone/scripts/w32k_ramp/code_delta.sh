#!/bin/bash
# cf#513, 2026-12-16: a new code snapshot of elisa ($CF/code_<new>, make_snapshot_slim.sh) to cf-513am, from the code
# folder of an earlier commit on the box, because the elisa uplink is slow (5.8 MB took 419 s at 18:43 UTC). In order:
# cp -a code_<base> code_<new>.part on the box (no __pycache__); rsync -a --delete of the elisa snapshot (no .git, no
# __pycache__): only the changed files go; the md5 of the tree on both sides; the final name at MATCH.
#   bash code_delta.sh <new sha8> <base sha8> >> logs/code_<new>_cf-513am.log 2>&1
set -uo pipefail
NEW="${1:?}"; BASE="${2:?}"; CF=/home/jupyter/cf_runs/cf-513; B=root@76.71.90.228; P=41463; D=/workspace/cf513/code_$NEW
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
x() { timeout "${T:-300}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) code_delta: $*"; }
t0=$(date +%s)
[ -d "$CF/code_$NEW" ] || { log "FAIL: no $CF/code_$NEW"; exit 2; }
x "[ ! -e $D ] && [ -d /workspace/cf513/code_$BASE ] && rm -rf $D.part && cp -a /workspace/cf513/code_$BASE $D.part && find $D.part -name __pycache__ -prune -exec rm -rf {} +" \
  || { log "FAIL: $D exists, or no code_$BASE on the box"; exit 2; }
out=$(timeout 1800 rsync -a --delete --stats --exclude .git --exclude __pycache__ -e "ssh -p $P $O" "$CF/code_$NEW/" "$B:$D.part/" < /dev/null 2>&1) \
  || { log "FAIL: rsync: $(tail -n 2 <<< "$out" | paste -sd' ')"; exit 2; }
log "rsync: $(grep -E 'Number of regular files transferred|Total bytes sent' <<< "$out" | paste -sd',')"
a=$(cd "$CF/code_$NEW" && bash -c "$SUMS"); b=$(x "cd $D.part && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || { log "FAIL: md5 of the tree: elisa $a box $b MISMATCH"; exit 2; }
x "mv $D.part $D" || { log "FAIL: the move to $D"; exit 2; }
log "code_$NEW (from code_$BASE on the box) in $(( $(date +%s) - t0 )) s: md5 of the tree elisa $a box $b MATCH"
