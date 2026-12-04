#!/bin/bash
# Copies the frozen code folder $CF/code_<sha8> of elisa to /workspace/cf513/code_<sha8> on one box, with an
# md5 check of the 2 trees (the formula of setup_box.sh: no .git, no __pycache__). The link of the box is slow
# (about 150 KB/s): the box first fills the folder from its copy of the old code SEED (a local rsync, no
# __pycache__, no overwrite), then rsync --delete from elisa sends only the changed files.
# Exit code 2 at a mismatch. cf#513, run brief round 5 (the switch to the fast code).
#   BOX=root@<ip> PORT=<port> CODE=code_<sha8> SEED=code_<sha8 of the old code> bash deploy_code_seeded.sh
set -uo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
H=/workspace/cf513
log() { echo "$(date -u +%FT%TZ) $BOX $*"; }
x() { timeout 600 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
x "mkdir -p $H/$CODE && rsync -a --ignore-existing --exclude __pycache__ $H/$SEED/ $H/$CODE/" || { log "seed failed"; exit 2; }
log "seeded from $H/$SEED"
timeout 1800 rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -p $PORT $OPTS" "$CF/$CODE/" "$BOX:$H/$CODE/" < /dev/null \
  || { log "rsync failed"; exit 2; }
a=$(cd "$CF/$CODE" && bash -c "$SUMS")
b=$(x "cd $H/$CODE && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || { log "$H/$CODE md5 MISMATCH elisa $a box $b"; exit 2; }
log "$H/$CODE md5 match $a"
x "cd $H/$CODE && md5sum train.py train_head.py score.py data.py model.py loss.py kernels.py timestral_blocks.py"
