#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md; setup_box3.sh of run 3): the code of run 3c on cf-528d (vast 67894569). The box keeps the base of run 3b (gcc, the
# packages, gift-eval, the GIFT-Eval data, /workspace/gift): setup_box3b.sh of scripts/runner3b/, steps 1 and 2, are done.
#   The code <sha> (git archive, no reports/, paper/, experiments/, then paper/data/gift_eval/seasonal_naive.csv of <sha>:
#   score.py reads it; the run-2 copy missed it, logs/code_fix_naive.log of runner2) to /home/jupyter/cf_runs/cf-528/code_<sha8>
#   and to /workspace/code_<sha8>: the md5 of the tree on both sides.
#   bash setup_box3c.sh <commit> >> logs/setup_box3c.log 2>&1
set -uo pipefail
COMMIT=${1:?}
WT=/tmp/contrastive-forecasting-528
SHA=$(git -C "$WT" rev-parse --short=8 "$COMMIT") || exit 2
B=root@91.226.144.238; P=40322; C=/home/jupyter/cf_runs/cf-528/code_$SHA; CODE=/workspace/code_$SHA
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${TO:-600}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_box3c: $*"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
NAIVE=paper/data/gift_eval/seasonal_naive.csv
if [ ! -e "$C" ]; then
  mkdir -p "$C" && git -C "$WT" archive "$SHA" | tar -x -C "$C" --exclude='reports' --exclude='paper' --exclude='experiments' || exit 2
  mkdir -p "$C/$(dirname $NAIVE)" && git -C "$WT" show "$SHA:$NAIVE" > "$C/$NAIVE" || exit 2
fi
a=$(cd "$C" && bash -c "$SUMS")
log "the elisa copy $C of $SHA: md5 of the tree $a; $NAIVE md5 $(md5sum "$C/$NAIVE" | cut -c1-32)"
x "[ ! -e $CODE ]" || { b=$(x "cd $CODE && $SUMS"); [ "$a" = "$b" ] && { log "$CODE exists on the box, md5 $b: MATCH"; exit 0; }; log "ABORT: $CODE exists on the box with md5 $b"; exit 2; }
timeout 600 rsync -a -e "ssh -p $P $O" "$C/" "$B:$CODE/" < /dev/null || { log "ABORT: rsync of the code"; exit 2; }
b=$(x "cd $CODE && $SUMS")
if [ -n "$b" ] && [ "$a" = "$b" ]; then log "$CODE md5 of the tree: elisa $a, box $b: MATCH"; else log "ABORT: $CODE md5 elisa $a, box $b: MISMATCH"; exit 2; fi
