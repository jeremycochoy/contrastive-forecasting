#!/bin/bash
# cf#513, 2026-12-15, the recovery after the crash of elisa (14:16-19:06 UTC): the setup of the phase-2 run folder on
# cf-513ah, in place of setup_box.sh (the box has its base setup from the d192h8 run). In order:
#   1. remove code_3c5e53e4.part (the partial copy from before the crash);
#   2. the 8 code files and the index of code_3c5e53e4 on the box: md5 = git 3c5e53e4 (the orchestrator made the folder);
#   3. the run folder box_train/<P2> to the box, then the md5 of the tree on both sides;
#   4. setup_done_<P2> (start_trainer_only.sh refuses a box without it).
# A failure prints ABORT and ends with exit code 2.
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
BOX=root@182.165.181.89; PORT=40006; SHA=3c5e53e41e6759123706a47155105f66c4bee10d
WT=$CF/runner/wt_sigrege01
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 600 ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) setup_phase2: $*"; }
fail() { log "ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
FILES="data.py kernels.py loss.py model.py score.py timestral_blocks.py train_head.py train.py gift_pretrain_index.json.gz"
x "rm -rf $H/code_3c5e53e4.part && [ ! -e $H/code_3c5e53e4.part ]" || fail "no removal of code_3c5e53e4.part"
log "code_3c5e53e4.part removed"
want=$(cd "$WT" && for f in $FILES; do echo "$(git show "$SHA:$f" | md5sum | cut -c1-32)  $f"; done)
got=$(x "cd $H/code_3c5e53e4 && md5sum $FILES")
[ -n "$got" ] && [ "$want" = "$got" ] || fail "code_3c5e53e4 on the box: the md5 of the 8 code files and the index differ from git $SHA"
log "code_3c5e53e4 on the box: the 8 code files and the index have the md5 of git ${SHA:0:8}"
x "[ ! -e $H/$P2 ]" || fail "$H/$P2 exists on the box"
timeout 600 rsync -a -e "ssh -p $PORT $O" "$CF/box_train/$P2/" "$BOX:$H/$P2/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train/$P2" && bash -c "$SUMS"); b=$(x "cd $H/$P2 && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$H/$P2 md5 MISMATCH $a $b"
log "$H/$P2 md5 match $a"
x "echo 'run $P2 code code_3c5e53e4 $SHA $(date -u +%FT%TZ) (recovery_1932/setup_phase2_box.sh)' > $H/setup_done_$P2" || fail "cannot write setup_done_$P2"
log "end: $H/setup_done_$P2 written"
