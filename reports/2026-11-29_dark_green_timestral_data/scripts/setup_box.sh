#!/bin/bash
# Set up one rented box for the run of #489, or for its cooldown. This is setup_box.sh of #482
# with these changes:
#   - No Hugging Face token reaches the box: the trainer and the head trainer read the stream with
#     no token. The script refuses a code folder with a token, and checks the box at its end.
#   - setup_base_box.sh (the packages, gift-eval and the GIFT-Eval data) in place of
#     setup_hp64_box.sh of #425, which copies a token.
#   - The score code (HEAD_CODE, make_head_code.sh) goes to ff/code.
#   1. The base, with each of its checks.
#   2. The run code folder, the run folder, the follower start script of the width-320 6 + 6 runs,
#      the TF32 head trainer and the score code, each with an md5 check.
# The script stops with exit code 2 at the first failure: a failed copy, an md5 mismatch or a check
# of the base that does not pass. Its last step writes the file setup_done_<run> in the box folder.
# start_box.sh and s3_box_copy.py (seed, init) refuse a box without this file. Run it before the
# run starts: the md5 check of the run folder fails when the box holds files of the run. For the
# cooldown on the box of the training, run it again with RUN=<the cooldown run>.
# The box keeps the layout of #425 (/workspace/hp64).
#   BOX=root@<ip> BOX_PORT=<port> CODE=code_<sha> HEAD_CODE=ff_code_<sha> RUN=<run> \
#     bash setup_box.sh >> $CF/logs/setup_<label>.log 2>&1
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; CODE="${CODE:?}"; HEAD_CODE="${HEAD_CODE:?}"; RUN="${RUN:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-489}"
HP="${HP64:-/home/jupyter/cf_runs/hp64}"
H="${BOX_H:-/workspace/hp64}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SETUP="${BASE_SETUP:-$HERE/setup_base_box.sh}"
FOLLOW=start_follow_w320e6f6_box.sh
HEADS=$HP/bench_1123/train_heads_tf32.py
HEADS_MD5="${HEADS_MD5:-6d3a59a1}"  # the TF32 head trainer of the dark green scores (PR #474)
DONE="$H/setup_done_$RUN"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 600 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
sums() { find . -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32; }

base_setup() {  # setup_base_box.sh, then each of its checks
  local out rc want
  out=$(BOX=$BOX BOX_PORT=$PORT bash "$BASE_SETUP" 2>&1); rc=$?
  echo "$out"
  [ "$rc" = 0 ] || fail "setup_base_box.sh ended with exit code $rc"
  for want in "pip rc 0" "gift-eval rc 0" "GIFT-Eval data md5 match" "imports rc 0"; do
    grep -qF "$want" <<< "$out" || fail "setup_base_box.sh gave no line '$want'"
  done
}

copy() {  # copy $1 of elisa to $2 on the box, then compare their md5
  local a b
  if [ -d "$1" ]; then
    timeout 3600 rsync -a --exclude '__pycache__' -e "ssh -p $PORT $OPTS" "$1/" "$BOX:$2/" < /dev/null \
      || fail "rsync of $1 failed"
    a=$(cd "$1" && sums)
    b=$(x "cd $2 && find . -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum" | cut -c1-32)
  else
    timeout 300 rsync -a -e "ssh -p $PORT $OPTS" "$1" "$BOX:$2" < /dev/null || fail "rsync of $1 failed"
    a=$(md5sum < "$1" | cut -c1-32)
    b=$(x "md5sum < $2" | cut -c1-32)
  fi
  [ -n "$b" ] && [ "$a" = "$b" ] || fail "$2 md5 MISMATCH $a $b"
  log "$2 md5 match $a"
}

no_token() {  # the token file of the code folder $1 of elisa is there, and empty
  [ -f "$1/experiments/hf_token.txt" ] || fail "no token file in $1 (an empty file: the anonymous mode)"
  [ ! -s "$1/experiments/hf_token.txt" ] || fail "a token in $1: the box of #489 gets no token"
}

no_token_on_box() {  # no token file of the box holds a byte
  local count
  count=$(x "find $H -name 'hf_token*' -type f -size +0c | wc -l" | tr -d ' ')
  [ "$count" = 0 ] || fail "the box holds a token in ${count:-an unknown count of} files under $H"
  log "no token on the box"
}

for folder in "$CODE" "$HEAD_CODE" "box_train/$RUN"; do
  [ -d "$CF/$folder" ] || fail "no $CF/$folder"
done
no_token "$CF/$CODE"
no_token "$CF/$HEAD_CODE"
[ "$(md5sum < "$HEADS" | cut -c1-8)" = "$HEADS_MD5" ] || fail "$HEADS is not md5 $HEADS_MD5"
x "rm -f $DONE" || fail "no ssh to $BOX"
x "command -v curl" > /dev/null || fail "no curl on the box: the S3 copies of pull_box.sh need it"
base_setup
copy "$CF/$CODE" "$H/$CODE"
copy "$CF/box_train/$RUN" "$H/$RUN"
copy "$HP/box/$FOLLOW" "$H/ff/$FOLLOW"
copy "$HEADS" "$H/ff/train_heads_tf32.py"
copy "$CF/$HEAD_CODE" "$H/ff/code"
no_token_on_box
x "echo 'run $RUN code $CODE head_code $HEAD_CODE $(date -u +%FT%TZ)' > $DONE" || fail "cannot write $DONE"
log "setup_box end: $DONE written"
