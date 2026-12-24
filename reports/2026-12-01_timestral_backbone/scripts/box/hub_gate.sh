#!/bin/bash
# The Hub gate of a box of cf#513 (round 3, after the slow link of cf-513b): 8 parallel anonymous
# range reads of 16 MB of one file of the training corpus GiftEvalPretrain (the trainer reads 16 MB
# chunks with 8 threads), and one read of 32 MB. The box passes when the 8 reads give at least
# MIN_MBS MB/s in total. The orchestrator asks for 2 passes, 30 minutes apart.
#   BOX=root@<ip> BOX_PORT=<port> INDEX=<gift_pretrain_index.json.gz> [MIN_MBS=30] bash hub_gate.sh
set -uo pipefail
BOX="${BOX:?}"; BOX_PORT="${BOX_PORT:?}"; INDEX="${INDEX:?}"; MIN_MBS="${MIN_MBS:-30}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) $*"; }
url=$(python3 - "$INDEX" <<'PY'
import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
files = sorted({(f[0], f[1]) for s in d['sources'].values() for f in s['files'] if len(f) > 1 and isinstance(f[1], int)},
               key=lambda f: -f[1])
name = files[0][0] if files else sorted({f[0] for s in d['sources'].values() for f in s['files']})[0]
print('https://huggingface.co/datasets/Salesforce/GiftEvalPretrain/resolve/%s/%s' % (d['revision'], name))
PY
)
[ -n "$url" ] || { log "ABORT: no file in $INDEX"; exit 2; }
out=$(timeout 300 ssh -n -p "$BOX_PORT" $O "$BOX" "u='$url'
one=\$(curl -s -L -m 120 -r 0-33554431 -o /dev/null -w '%{speed_download} %{size_download}' \"\$u\")
s=\$(date +%s.%N)
sizes=\$(seq 1 8 | xargs -P 8 -I{} sh -c 'curl -s -L -m 150 -r \$(( {} * 16777216 ))-\$(( {} * 16777216 + 16777215 )) -o /dev/null -w \"%{size_download}\n\" \"\$0\"' \"\$u\" | awk '{t += \$1} END {print t}')
e=\$(date +%s.%N)
echo \$one \$sizes \$s \$e")
read -r one_speed one_size sizes s e <<< "$out"
[ -n "${e:-}" ] || { log "ABORT: no answer from the box ($out)"; exit 2; }
total=$(python3 -c "print('%.1f' % ($sizes / ($e - $s) / 1e6))")
log "hub gate: one read of 32 MB $(python3 -c "print('%.1f' % ($one_speed / 1e6))") MB/s ($one_size bytes); 8 parallel reads of 16 MB: $(python3 -c "print('%.0f' % ($sizes / 1e6))") MB in $(python3 -c "print('%.1f' % ($e - $s))") s = $total MB/s in total (gate $MIN_MBS)"
python3 -c "import sys; sys.exit(0 if $total >= $MIN_MBS and $sizes >= 8 * 16777216 else 1)" && { log "hub gate: PASS"; exit 0; }
log "hub gate: FAIL"; exit 1
