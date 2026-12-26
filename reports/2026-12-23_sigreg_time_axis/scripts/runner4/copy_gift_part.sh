#!/bin/bash
# cf#528 run 2 (box cf-528b): a second process for a part of the copy of copy_gift_anon.sh (run 1), to make the copy faster.
# On cf-528b each HTTP connection gives about 6.5 MB/s, thus the 16 workers of copy_gift_anon.sh give about 110 MB/s. This
# script downloads only the top folders of its arguments (--include <folder>/*), with the same tool, revision, settings and
# destination (no token, HF_HUB_DISABLE_XET=1, 16 workers, no cache-*.arrow). copy_gift_anon.sh then finds these files done
# and skips them. check_local_copy.py --sha256 checks each file of the index after the copy.
#   (on the box) setsid -f nohup bash copy_gift_part.sh <name> <folder> [<folder> ...] > /workspace/logs/copy_gift_<name>.log 2>&1 < /dev/null
set -uo pipefail
NAME=${1:?}; shift
DEST="${DEST:-/workspace/gift}"; REV=6830b624de7ed2b3d3e5b85bb6959d81dcc5d874; V=/workspace/hf_venv
log() { echo "$(date -u +%FT%TZ) copy $NAME: $*"; }
[ -x "$V/bin/hf" ] || { log "ABORT: no $V/bin/hf (copy_gift_anon.sh makes it)"; exit 2; }
inc=(); for d in "$@"; do inc+=(--include "$d/*"); done
log "start: $# folders ($1 to ${!#}) to $DEST, revision $REV, no token"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=/workspace/hf_home
start=$(date +%s); rc=1
for try in $(seq 1 30); do
  "$V/bin/hf" download Salesforce/GiftEvalPretrain --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 16 \
    "${inc[@]}" --exclude "*/cache-*.arrow" 2>&1 | tail -n 3
  rc=${PIPESTATUS[0]}; log "try $try: hf download rc $rc"
  [ "$rc" = 0 ] && break; sleep 30
done
log "end: rc $rc, $(( ($(date +%s) - start) / 60 )) min, $(du -scB1000000000 "${@/#/$DEST/}" 2> /dev/null | tail -n 1 | cut -f1) GB in its folders"
exit "$rc"
