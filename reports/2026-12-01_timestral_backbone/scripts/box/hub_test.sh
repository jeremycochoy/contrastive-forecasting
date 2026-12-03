#!/bin/bash
# The Hub tests of a box of cf#513, with no token (post_rent_tsmix.sh of #489, steps 2 and 3):
# 40 anonymous range reads of 1 kB of the GIFT-Eval data, 40 of 40 files of the training corpus
# GiftEvalPretrain (the revision of the index of the code), 8 at a time, and 3 range reads of 32 MB.
# More than 2 failures in a test: exit code 2. The codes 401, 403 and 429 mean that the stream fails.
#   BOX=root@<ip> BOX_PORT=<port> INDEX=<gift_pretrain_index.json.gz> bash hub_test.sh
set -uo pipefail
BOX="${BOX:?}"; BOX_PORT="${BOX_PORT:?}"; INDEX="${INDEX:?}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
fails() { python3 -c "import sys; t=sys.stdin.read().split(); print(40 - sum(int(t[i]) for i in range(0, len(t) - 1, 2) if t[i+1] == '206'))"; }
codes=$(timeout 300 ssh -n -p "$BOX_PORT" $O $BOX 'seq 1 40 | xargs -P 8 -I{} sh -c "curl -s -L -m 30 -r {}000-{}999 -o /dev/null -w \"%{http_code}\n\" https://huggingface.co/datasets/Salesforce/GiftEval/resolve/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0/LOOP_SEATTLE/5T/data-00000-of-00001.arrow"' | sort | uniq -c | tr '\n' ' ')
f1=$(echo "$codes" | fails)
log "hub test, GIFT-Eval data: $codes(failures: $f1 of 40)"
TMP=$(mktemp)
python3 - "$INDEX" > "$TMP" <<'PY'
import gzip, json, random, sys
d = json.load(gzip.open(sys.argv[1]))
rev = d['revision']
files = sorted({f[0] for s in d['sources'].values() for f in s['files']})
random.Random(513).shuffle(files)
for f in files[:40]:
    print('https://huggingface.co/datasets/Salesforce/GiftEvalPretrain/resolve/%s/%s' % (rev, f))
PY
timeout 60 scp -P "$BOX_PORT" $O "$TMP" $BOX:/tmp/hubtest_urls.txt || { log "ABORT: no scp to the box"; exit 2; }
rm -f "$TMP"
codes=$(timeout 600 ssh -n -p "$BOX_PORT" $O $BOX 'cat /tmp/hubtest_urls.txt | xargs -P 8 -I{} sh -c "curl -s -L -m 60 -r 0-999 -o /dev/null -w \"%{http_code}\n\" {}"' | sort | uniq -c | tr '\n' ' ')
f2=$(echo "$codes" | fails)
log "hub test, training corpus GiftEvalPretrain: $codes(failures: $f2 of 40; codes 401/403/429: $(echo "$codes" | grep -o -E ' (401|403|429)' | wc -l))"
speed=$(timeout 300 ssh -n -p "$BOX_PORT" $O $BOX 'u=$(head -n 1 /tmp/hubtest_urls.txt); for k in 1 2 3; do curl -s -L -m 120 -r 0-33554431 -o /dev/null -w "%{speed_download} " $u; done')
log "stream speed: 3 range reads of 32 MB: $(echo "$speed" | awk '{printf "%.1f, %.1f, %.1f MB/s", $1/1e6, $2/1e6, $3/1e6}')"
[ "$f1" -le 2 ] && [ "$f2" -le 2 ] || { log "ABORT: a Hub test failed"; exit 2; }
log "hub tests pass"
