#!/bin/bash
# cf#513, 2026-12-22 (cf-513az, run_ablation_brief.md): v2 (13:2x UTC): 30 tries in place of 5 (the network of this host stalls for minutes, and a stall can end a try).
# copy_gift.sh of the report scripts with the plain HTTP download of the Hub
# (HF_HUB_DISABLE_XET=1, 16 workers) in place of the Xet mode: on cf-513az the Xet client lost its connections to the CDN (TCP
# time-outs, errno 110) from 12:47 UTC and fell to 0-25 MB/s, while plain range reads of the same box gave 121 MB/s (the token)
# and 145 MB/s (no token) for each stream. A new start continues the copy (the whole files stay). The rest of the text:
# The local copy of GiftEvalPretrain on a box of cf#513 (README.md, "A local copy of GiftEvalPretrain"): hf download at the
# revision of the index, in the high-performance mode of Xet, with 8 workers, into DEST. A virtual environment holds the
# download tool, so the packages of the run do not change. The token comes from the root-only file of the box. It writes
# the folder size and the rate each minute to the log. A new start continues the copy.
#   setsid -f nohup bash copy_gift.sh > /workspace/logs/copy_gift.log 2>&1 < /dev/null   (on the box)
set -uo pipefail
DEST="${DEST:-/workspace/gift}"; REV=6830b624de7ed2b3d3e5b85bb6959d81dcc5d874; V=/workspace/hf_venv
log() { echo "$(date -u +%FT%TZ) copy: $*"; }
rx() { cat /sys/class/net/*/statistics/rx_bytes | paste -sd+ | bc 2> /dev/null || python3 -c "import glob; print(sum(int(open(p).read()) for p in glob.glob('/sys/class/net/*/statistics/rx_bytes')))"; }
[ -x "$V/bin/hf" ] || { python3 -m venv "$V" && "$V/bin/pip" install -q -U huggingface_hub hf_xet || { log "ABORT: no download tool"; exit 2; }; }
log "start: $("$V/bin/pip" list 2> /dev/null | grep -i -E '^(huggingface|hf-xet|hf_xet)' | tr -s ' ' | paste -sd',') to $DEST, revision $REV"
export HF_TOKEN="$(cat /root/.cf513_hf_token)" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=/workspace/hf_home
start=$(date +%s); rx0=$(rx)
( last=$rx0; t=$start; while sleep 60; do now=$(date +%s); r=$(rx); log "$(du -sBG "$DEST" 2> /dev/null | cut -f1) in $DEST, $(( (r - last) / (now - t) / 1000000 )) MB/s in the last minute, $(( (r - rx0) / (now - start) / 1000000 )) MB/s since the start"; last=$r; t=$now; done ) &
meter=$!
for try in $(seq 1 30); do
  "$V/bin/hf" download Salesforce/GiftEvalPretrain --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 16 \
    --exclude "*/cache-*.arrow" 2>&1 | tail -n 3
  rc=${PIPESTATUS[0]}; log "try $try: hf download rc $rc"
  [ "$rc" = 0 ] && break; sleep 30
done
kill "$meter"; took=$(( $(date +%s) - start ))
log "end: rc $rc, $(du -sB1000000000 "$DEST" | cut -f1) GB in $((took / 60)) min, $(( ($(rx) - rx0) / took / 1000000 )) MB/s in the mean"
exit "$rc"
