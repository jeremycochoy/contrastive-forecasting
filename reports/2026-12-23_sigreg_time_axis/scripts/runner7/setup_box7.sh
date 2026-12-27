#!/bin/bash
# cf#528 λ=1/10 (run_brief_lambda10.md): the base and the code trees on the box of box.env (rent7.sh), from elisa. setup_box6.sh
# of runner6 with code folders of elisa in place of commits (the run tree is 33e5df3d with a patch, not a commit):
#   1. gcc (Triton needs it): apt-get.
#   2. seed_gift_eval.sh (the GIFT-Eval data of the scores, about 1.6 GB, from the Hub with no token), then setup_base_box.sh of
#      run 1 (/home/jupyter/cf_runs/cf-528/box/): the md5 check of the GIFT-Eval tree against elisa, gift-eval, and the pinned
#      packages (no package of less than 7 days). No copy of GiftEvalPretrain (the brief: the run reads the Hub stream).
#   3. Each code folder <dir>:<md5> of elisa to /workspace/<basename of dir> (rsync, no __pycache__): the md5 of the tree (the
#      SUMS of setup_box6.sh) must be <md5> on elisa and on the box.
#        code_33e5df3d_cdn  86bb314cdc8c743f64d40d986cd4ae60  33e5df3d + scripts/cdn_fetch_33e5df3d.patch of 67d64ca2: the trainer
#                                                             and the heads (the Hub stream).
#        code_33e5df3d      4045c5bf525f603d15093bdd087b6c3a  33e5df3d: the scores (score.env of run 3b, unchanged) and part 2 of
#                                                             the args check (the reference code).
#   [SKIP_BASE=1] bash setup_box7.sh <dir>:<md5> [<dir>:<md5> ...] >> logs/setup_box7.log 2>&1
set -uo pipefail
TREES=("$@"); [ ${#TREES[@]} -ge 1 ] || exit 2
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2; BOXD=/home/jupyter/cf_runs/cf-528/box
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${TO:-600}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_box7: $*"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
L=${SETUP_LOGS:-$W/logs}; mkdir -p "$L"
log "start: $LABEL ($B -p $P), code trees ${TREES[*]}"
if [ "${SKIP_BASE:-0}" != 1 ]; then
# 1. gcc
x 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "apt-get install gcc rc $?"; gcc --version | head -n 1' 2>&1 | sed "s/^/$(date -u +%FT%TZ) setup_box7: 1. /"
# 2. the GIFT-Eval data, gift-eval and the packages
BOX=$B BOX_PORT=$P bash "$BOXD/seed_gift_eval.sh" > "$L/seed_gift_eval.log" 2>&1; log "2. seed_gift_eval.sh rc $?: $(tail -n 3 "$L/seed_gift_eval.log" | paste -sd'|')"
BOX=$B BOX_PORT=$P bash "$BOXD/setup_base_box.sh" > "$L/setup_base_box.log" 2>&1; log "2. setup_base_box.sh rc $?: $(grep -E 'md5|imports rc|pip rc|base end' "$L/setup_base_box.log" | paste -sd'|')"
fi
# 3. the code trees
for T in "${TREES[@]}"; do
  C=${T%%:*}; WANT=${T##*:}; CODE=/workspace/$(basename "$C")
  a=$(cd "$C" && bash -c "$SUMS")
  [ "$a" = "$WANT" ] || { log "3. ABORT: the elisa tree $C has md5 $a, not $WANT"; exit 2; }
  log "3. the elisa tree $C: md5 $a (= $WANT)"
  if x "[ -e $CODE ]"; then b=$(x "cd $CODE && $SUMS"); [ "$a" = "$b" ] && { log "3. $CODE exists on the box, md5 $b: MATCH"; continue; }; log "3. ABORT: $CODE exists on the box with md5 $b"; exit 2; fi
  timeout 600 rsync -a --exclude='__pycache__' -e "ssh -p $P $O" "$C/" "$B:$CODE/" < /dev/null || { log "3. ABORT: rsync of $C"; exit 2; }
  b=$(x "cd $CODE && $SUMS")
  if [ -n "$b" ] && [ "$a" = "$b" ]; then log "3. $CODE md5 of the tree: elisa $a, box $b: MATCH"; else log "3. ABORT: $CODE md5 elisa $a, box $b: MISMATCH"; exit 2; fi
done
log "end"
