#!/bin/bash
# cf#528 run 3b (run_brief_r3b.md): the base and the code of run 3b on the new box cf-528d (vast 67894569), from elisa, as
# setup_box2.sh of run 2 (scripts/runner2/) and setup_box3.sh of run 3:
#   1. gcc (Triton needs it): apt-get.
#   2. seed_gift_eval.sh, then setup_base_box.sh of run 1 (/home/jupyter/cf_runs/cf-528/box/): the GIFT-Eval data with the md5
#      check of the tree against elisa, gift-eval, and the pinned packages (no package of less than 7 days).
#   3. The code <commit> (git archive, no reports/, paper/, experiments/, then paper/data/gift_eval/seasonal_naive.csv of the
#      commit: score.py reads it) to /home/jupyter/cf_runs/cf-528/code_<sha8> and to /workspace/code_<sha8>: the md5 of the tree
#      on both sides.
#   bash setup_box3b.sh <commit> >> logs/setup_box3b.log 2>&1
set -uo pipefail
COMMIT=${1:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT=/tmp/contrastive-forecasting-528
SHA=$(git -C "$WT" rev-parse --short=8 "$COMMIT") || exit 2
B=root@91.226.144.238; P=40322; BOXD=/home/jupyter/cf_runs/cf-528/box
C=/home/jupyter/cf_runs/cf-528/code_$SHA; CODE=/workspace/code_$SHA
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${TO:-600}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_box3b: $*"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
NAIVE=paper/data/gift_eval/seasonal_naive.csv
L=$W/logs; mkdir -p "$L"
log "start: cf-528d ($B -p $P), code $SHA"
# 1. gcc
x 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "apt-get install gcc rc $?"; gcc --version | head -n 1' 2>&1 | sed "s/^/$(date -u +%FT%TZ) setup_box3b: 1. /"
# 2. the GIFT-Eval data, gift-eval and the packages
BOX=$B BOX_PORT=$P bash "$BOXD/seed_gift_eval.sh" > "$L/seed_gift_eval.log" 2>&1; log "2. seed_gift_eval.sh rc $?: $(tail -n 3 "$L/seed_gift_eval.log" | paste -sd'|')"
BOX=$B BOX_PORT=$P bash "$BOXD/setup_base_box.sh" > "$L/setup_base_box.log" 2>&1; log "2. setup_base_box.sh rc $?: $(grep -E 'md5|imports rc|pip rc|base end' "$L/setup_base_box.log" | paste -sd'|')"
# 3. the code
if [ ! -e "$C" ]; then
  mkdir -p "$C" && git -C "$WT" archive "$SHA" | tar -x -C "$C" --exclude='reports' --exclude='paper' --exclude='experiments' || exit 2
  mkdir -p "$C/$(dirname $NAIVE)" && git -C "$WT" show "$SHA:$NAIVE" > "$C/$NAIVE" || exit 2
fi
a=$(cd "$C" && bash -c "$SUMS")
log "3. the elisa copy $C of $SHA: md5 of the tree $a; $NAIVE md5 $(md5sum "$C/$NAIVE" | cut -c1-32)"
x "[ ! -e $CODE ]" || { log "3. ABORT: $CODE exists on the box"; exit 2; }
timeout 600 rsync -a -e "ssh -p $P $O" "$C/" "$B:$CODE/" < /dev/null || { log "3. ABORT: rsync of the code"; exit 2; }
b=$(x "cd $CODE && $SUMS")
if [ -n "$b" ] && [ "$a" = "$b" ]; then log "3. $CODE md5 of the tree: elisa $a, box $b: MATCH"; else log "3. ABORT: $CODE md5 elisa $a, box $b: MISMATCH"; exit 2; fi
log "end"
