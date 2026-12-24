#!/bin/bash
# Set up the rented box of cf#513 for one run. This is setup_box.sh of #489 with these changes:
#   - The clean code at the root of the repository: the code folder is the frozen snapshot of the
#     reviewed sha ($CF/code_<sha8>, a worktree with no experiments/). It goes to $H/code_<sha8> with
#     rsync --delete, and its md5 (no .git, no __pycache__) must be the md5 of elisa.
#   - The run folder of make_run.sh ($CF/box_train/<run>) goes to $H/<run>, with an md5 check.
#   - No head trainer and no score code of #425: train_head.py and score.py of the code folder.
#   - No Hugging Face token on the box: no HF_TOKEN in the environment of a login shell, no token
#     file in the HF cache, no hf_token file under $H. The stream is anonymous (brief of cf#513).
#   1. The base (setup_base_box.sh), with each of its checks.
#   2. The code folder and the run folder, each with an md5 check, then the token check.
# Exit code 2 at the first failure. The last step writes $H/setup_done_<run>: start_run.sh refuses a
# box without it. Run it before the start of the run: the md5 check of the run folder fails when the
# box holds files of the run.
#   BOX=root@<ip> BOX_PORT=<port> CODE=code_<sha8> RUN=<run> bash setup_box.sh >> $CF/logs/setup_<label>.log 2>&1
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; CODE="${CODE:?}"; RUN="${RUN:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SETUP="${BASE_SETUP:-$HERE/setup_base_box.sh}"
DONE="$H/setup_done_$RUN"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 600 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'

base_setup() {  # setup_base_box.sh, then each of its checks
  local out rc want
  out=$(BOX=$BOX BOX_PORT=$PORT bash "$BASE_SETUP" 2>&1); rc=$?
  echo "$out"
  [ "$rc" = 0 ] || fail "setup_base_box.sh ended with exit code $rc"
  for want in "pip rc 0" "gift-eval rc 0" "GIFT-Eval data md5 match" "imports rc 0"; do
    grep -qF "$want" <<< "$out" || fail "setup_base_box.sh gave no line '$want'"
  done
}

copy() {  # copy the folder $1 of elisa to $2 on the box ($3: extra rsync options), then compare their md5
  local a b
  timeout 3600 rsync -a $3 --exclude .git --exclude __pycache__ -e "ssh -p $PORT $OPTS" "$1/" "$BOX:$2/" < /dev/null \
    || fail "rsync of $1 failed"
  a=$(cd "$1" && bash -c "$SUMS")
  b=$(x "cd $2 && $SUMS")
  [ -n "$b" ] && [ "$a" = "$b" ] || fail "$2 md5 MISMATCH $a $b"
  log "$2 md5 match $a"
}

for folder in "$CODE" "box_train/$RUN"; do
  [ -d "$CF/$folder" ] || fail "no $CF/$folder"
done
[ -z "$(git -C "$CF/$CODE" status --porcelain 2>/dev/null)" ] || fail "$CF/$CODE has changes: not the frozen snapshot"
log "code $CODE: commit $(git -C "$CF/$CODE" rev-parse HEAD)"
x "rm -f $DONE; mkdir -p $H" || fail "no ssh to $BOX"
x "command -v curl" > /dev/null || fail "no curl on the box: the S3 copies need it"
# The CPU quota (cpu.max of the cgroup: <quota> <period>, or max) against the threads of run.env. A box with
# cgroup v1 (cf-513l, 2026-12-10) has no cpu.max: then cpu/cpu.cfs_quota_us and cpu/cpu.cfs_period_us (-1: no limit).
need=$(source "$CF/box_train/$RUN/run.env" && echo $((TRAIN_THREADS + MAX_HEADS * HEAD_THREADS + SCORE_THREADS)))
read -r quota period nproc < <(x 'if [ -e /sys/fs/cgroup/cpu.max ]; then q=$(cat /sys/fs/cgroup/cpu.max); else
  q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"; fi; echo $q $(nproc)')
if [ "$quota" = max ] || [ "$quota" = -1 ]; then cpus=$nproc; else cpus=$(echo "scale=2; $quota / $period" | bc); fi
[ "$(echo "$cpus >= $need" | bc)" = 1 ] || fail "CPU quota $cpus CPUs (cgroup quota $quota $period) < $need threads of run.env"
log "CPU quota $cpus CPUs (cgroup quota $quota $period, nproc $nproc) >= $need threads of run.env"
base_setup
copy "$CF/$CODE" "$H/$CODE" --delete
copy "$CF/box_train/$RUN" "$H/$RUN" ""
count=$(x "bash -lc 'env | grep -c -E \"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN)=.\"'; ls ~/.cache/huggingface/token 2>/dev/null | wc -l; find $H -name 'hf_token*' -type f -size +0c | wc -l" | paste -sd+ | bc)
[ "$count" = 0 ] || fail "the box holds a Hugging Face token ($count places: login env, HF cache, hf_token files)"
log "no Hugging Face token on the box"
x "echo 'run $RUN code $CODE $(git -C "$CF/$CODE" rev-parse HEAD) $(date -u +%FT%TZ)' > $DONE" || fail "cannot write $DONE"
log "setup_box end: $DONE written"
