#!/bin/bash
# cf#513, 2026-12-23 21:1x UTC (cf-513bj): a second anonymous download beside copy_gift.sh, for the last empty folders of the sorted list
# (/workspace/logs/copy_part2_dirs.txt, about 258 GB). The first download (Xet) slowed to about 90 MB/s and the link takes about 154 MB/s.
# Plain HTTP (HF_HUB_DISABLE_XET=1), 16 workers, the same revision and the same exclude. The 2 downloads share the locks and the metadata
# of /workspace/gift/.cache/huggingface, so a file comes once. check_local_copy.py --sha256 checks each file at the end (ready_bj.sh).
#   setsid -f nohup bash copy_gift_part2.sh > /workspace/logs/copy_gift_part2.log 2>&1 < /dev/null   (on the box)
set -uo pipefail
DEST=/workspace/gift; REV=6830b624de7ed2b3d3e5b85bb6959d81dcc5d874; V=/workspace/hf_venv
log() { echo "$(date -u +%FT%TZ) part2: $*"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=/workspace/hf_home HF_HUB_DISABLE_IMPLICIT_TOKEN=1
INC=(); while read -r d; do [ -n "$d" ] && INC+=(--include "$d/*"); done < /workspace/logs/copy_part2_dirs.txt
log "start: $(( ${#INC[@]} / 2 )) folders, plain HTTP, 16 workers"
for try in 1 2 3 4 5 6 7 8; do
  "$V/bin/hf" download Salesforce/GiftEvalPretrain --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 16 \
    --exclude "*/cache-*.arrow" "${INC[@]}" 2>&1 | tail -n 3
  rc=${PIPESTATUS[0]}; log "try $try: hf download rc $rc"
  [ "$rc" = 0 ] && break; sleep 30
done
log "end: rc $rc"
