#!/bin/bash
# cf#528 run 2 (run_brief_r2.md): the base of the box cf-528b (vast 67822681), from elisa, as for cf-528a of run 1.
#   1. gcc (Triton needs it): apt-get, as setup_ar.sh of cf#513.
#   2. seed_gift_eval.sh, then setup_base_box.sh of run 1 (/home/jupyter/cf_runs/cf-528/box/): the GIFT-Eval data with the
#      md5 check of the tree against elisa, gift-eval, and the pinned packages (no package of less than 7 days).
#   3. The code 0efdb47f (git archive, no reports/, paper/, experiments/) to /workspace/code_0efdb47f: the md5 of the tree
#      on both sides must be that of the elisa copy (/home/jupyter/cf_runs/cf-528/code_0efdb47f).
#   bash setup_box2.sh >> logs/setup_box2.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=root@154.59.156.9; P=24973; BOXD=/home/jupyter/cf_runs/cf-528/box
SHA=0efdb47f; C=/home/jupyter/cf_runs/cf-528/code_$SHA; CODE=/workspace/code_$SHA
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${TO:-600}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_box2: $*"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
L=$W/logs; mkdir -p "$L"
log "start: cf-528b ($B -p $P)"
# 1. gcc
x 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /tmp/apt_update.log 2>&1; echo "apt-get update rc $?"; apt-get install -y -qq gcc > /tmp/apt_gcc.log 2>&1; echo "apt-get install gcc rc $?"; gcc --version | head -n 1' 2>&1 | sed "s/^/$(date -u +%FT%TZ) setup_box2: 1. /"
# 2. the GIFT-Eval data, gift-eval and the packages
BOX=$B BOX_PORT=$P bash "$BOXD/seed_gift_eval.sh" > "$L/seed_gift_eval.log" 2>&1; log "2. seed_gift_eval.sh rc $?: $(tail -n 3 "$L/seed_gift_eval.log" | paste -sd'|')"
BOX=$B BOX_PORT=$P bash "$BOXD/setup_base_box.sh" > "$L/setup_base_box.log" 2>&1; log "2. setup_base_box.sh rc $?: $(grep -E 'md5|imports rc|pip rc|base end' "$L/setup_base_box.log" | paste -sd'|')"
# 3. the code
a=$(cd "$C" && bash -c "$SUMS")
x "[ ! -e $CODE ]" || { log "ABORT: $CODE exists on the box"; exit 2; }
timeout 600 rsync -a -e "ssh -p $P $O" "$C/" "$B:$CODE/" < /dev/null || { log "ABORT: rsync of the code"; exit 2; }
b=$(x "cd $CODE && $SUMS")
if [ -n "$b" ] && [ "$a" = "$b" ]; then log "3. $CODE md5 of the tree: elisa $a, box $b: MATCH"; else log "3. ABORT: $CODE md5 elisa $a, box $b: MISMATCH"; exit 2; fi
log "end"
