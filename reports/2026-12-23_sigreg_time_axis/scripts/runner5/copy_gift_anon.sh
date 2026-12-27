#!/bin/bash
# cf#528 (box cf-528a): the local copy of GiftEvalPretrain with no Hub token (the cf#513 orchestrator, 2026-12-23:
# both tokens serve cf#513 runs; card #520: a request with no token gets no egress warning). The plain HTTP download
# of copy_gift_http.sh (cf#513, box_ax: HF_HUB_DISABLE_XET=1, 16 workers, 250-300 MB/s on cf-513ax), at the revision of
# the package index, without the 6 cache files that the index does not read. A new start continues the copy.
#   setsid -f nohup bash copy_gift_anon.sh > /workspace/logs/copy_gift.log 2>&1 < /dev/null   (on the box)
set -uo pipefail
DEST="${DEST:-/workspace/gift}"; REV=6830b624de7ed2b3d3e5b85bb6959d81dcc5d874; V=/workspace/hf_venv
log() { echo "$(date -u +%FT%TZ) copy: $*"; }
rx() { python3 -c "import glob; print(sum(int(open(p).read()) for p in glob.glob('/sys/class/net/*/statistics/rx_bytes')))"; }
if [ ! -x "$V/bin/hf" ]; then
  python3 -m venv "$V" && "$V/bin/pip" install -q pip==26.2.2 \
    && "$V/bin/pip" install -q --uploaded-prior-to=P7D huggingface_hub hf_xet || { log "ABORT: no download tool"; exit 2; }
fi
log "start: $("$V/bin/pip" list 2> /dev/null | grep -i -E '^(huggingface|hf-xet|hf_xet)' | tr -s ' ' | paste -sd',') to $DEST, revision $REV, no token"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=/workspace/hf_home
start=$(date +%s); rx0=$(rx)
( last=$rx0; t=$start; while sleep 60; do now=$(date +%s); r=$(rx); log "$(du -sBG "$DEST" 2> /dev/null | cut -f1) in $DEST, $(( (r - last) / (now - t) / 1000000 )) MB/s in the last minute, $(( (r - rx0) / (now - start) / 1000000 )) MB/s since the start"; last=$r; t=$now; done ) &
meter=$!
rc=1
for try in $(seq 1 30); do
  "$V/bin/hf" download Salesforce/GiftEvalPretrain --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 16 \
    --exclude "*/cache-*.arrow" 2>&1 | tail -n 3
  rc=${PIPESTATUS[0]}; log "try $try: hf download rc $rc"
  [ "$rc" = 0 ] && break; sleep 30
done
kill "$meter"; took=$(( $(date +%s) - start ))
log "end: rc $rc, $(du -sB1000000000 "$DEST" | cut -f1) GB in $((took / 60)) min, $(( ($(rx) - rx0) / took / 1000000 )) MB/s in the mean"
exit "$rc"
