#!/bin/bash
# cf#513, 2026-12-25: hub_rate.sh of scripts/sigrege01 with hub_rate_box_t2.py (the token file /root/.cf513_hf_token2: cf-513bm has token 2 only).
# The Hub download rate of a new box of cf#513 (the move of timestral_w4096_tau03_sigrege01, 2026-12-04): 16 parallel
# range reads of MB MB each, 4 in each of the 4 first large files of the training corpus GiftEvalPretrain, with the Hub
# token of the box when it has one (/root/.cf513_hf_token, through a root-only header file: no token on a command
# line). The rate is the bytes of the network interfaces of the box over the wall time of the reads. The box passes at
# MIN MB/s or more (the orchestrator: 80 MB/s, the rate of cf-513e before its link slowed down). Exit code 0 at a
# pass, 1 at a fail, 2 at an error.
#   BOX=root@<ip> BOX_PORT=<port> INDEX=<gift_pretrain_index.json.gz> [MB=64] [MIN=80] bash hub_rate.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${BOX_PORT:?}"; INDEX="${INDEX:?}"; MB="${MB:-64}"; MIN="${MIN:-80}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
HERE=/home/jupyter/cf_runs/cf-513/runner/box_bk
log() { echo "$(date -u +%FT%TZ) $*"; }
urls=$(python3 -c "
import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
files = sorted({(f[0], f[1]) for s in d['sources'].values() for f in s['files'] if len(f) > 1 and isinstance(f[1], int)},
               key=lambda f: (-f[1], f[0]))
print(' '.join('https://huggingface.co/datasets/Salesforce/GiftEvalPretrain/resolve/%s/%s' % (d['revision'], f[0])
               for f in files[:4]))" "$INDEX")
[ -n "$urls" ] || { log "ABORT: no file in $INDEX"; exit 2; }
timeout 60 scp -q -P "$PORT" $O "$HERE/hub_rate_box_t2.py" "$BOX:/tmp/hub_rate_box.py" || { log "ABORT: no scp to the box"; exit 2; }
out=$(timeout 600 ssh -n -p "$PORT" $O "$BOX" "python3 /tmp/hub_rate_box.py $MB $urls" 2>&1)
read -r got nic secs mode expected <<< "$out"
[[ "${got:-}" =~ ^[0-9]+$ && "${secs:-}" =~ ^[0-9.]+$ && "${expected:-}" =~ ^[0-9]+$ ]] || { log "ABORT: no answer from the box ($out)"; exit 2; }
rate=$(python3 -c "print('%.1f' % ($nic / $secs / 1e6))")
log "hub rate ($mode): 16 parallel range reads of up to $MB MB: $(python3 -c "print('%.0f' % ($got / 1e6))") MB of $(python3 -c "print('%.0f' % ($expected / 1e6))") MB in $(python3 -c "print('%.1f' % $secs)") s; network interfaces $rate MB/s (gate $MIN)"
python3 -c "import sys; sys.exit(0 if $rate >= $MIN and $got >= $expected * 0.99 else 1)" && { log "hub rate: PASS"; exit 0; }
log "hub rate: FAIL"; exit 1
