#!/bin/bash
# Put the check files of round 4 of cf#513 on a box, each with an md5 check:
#   $H/gpu_check/: gpu_check_box.sh, and the align 2k save of the smoke run of 4,096 values (the backbone of the head
#   step of the GPU check). With TEST=1 also its optimizer file (a test of first_save_check.sh on that save).
#   $H/first_save/: first_save_check.sh and raw_b4_check.py (the 2 files in one folder).
#   BOX=root@<ip> BOX_PORT=<port> [TOOLS=$CF/tools_r11] [TEST=1] bash deploy_checks.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
TOOLS="${TOOLS:-$CF/tools_r11}"
SMOKE="${SMOKE:-$CF/smoke_w4096/smoke_w4096_align_2k.pth}"
OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fail() { log "ABORT: $*"; exit 2; }
x() { timeout 120 ssh -n -p "$PORT" $OPTS "$BOX" "$@"; }
put() {  # put <file of elisa> <folder of the box>
  local a b
  timeout 900 rsync -a -e "ssh -p $PORT $OPTS" "$1" "$BOX:$2/" < /dev/null || fail "copy of $1 failed"
  a=$(md5sum < "$1" | cut -c1-32); b=$(x "md5sum < $2/$(basename "$1")" | cut -c1-32)
  [ "$a" = "$b" ] || fail "$2/$(basename "$1"): md5 MISMATCH $a $b"
  log "$2/$(basename "$1"): md5 match $a"
}
x "mkdir -p $H/gpu_check $H/first_save" || fail "no ssh to $BOX"
put "$TOOLS/gpu_check_box.sh" "$H/gpu_check"
put "$SMOKE" "$H/gpu_check"
[ "${TEST:-0}" = 1 ] && put "${SMOKE%.pth}_optimizer.pth" "$H/gpu_check"
put "$TOOLS/first_save_check.sh" "$H/first_save"
put "$TOOLS/raw_b4_check.py" "$H/first_save"
