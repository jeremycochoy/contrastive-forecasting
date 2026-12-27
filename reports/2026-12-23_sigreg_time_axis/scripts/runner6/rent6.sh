#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): rent the 2-GPU box cf-528i, as cf-528h (runner5/rent5.sh):
# vastrun-forward (vastrun-kit#45 is open: vastrun-provision has no disk option), then the kit functions boot.wait_for_boot,
# ssh.attach_ssh_key and ssh.wait_for_ssh, then vastrun-rename. New: it writes box.env (ID, LABEL, B, P), which the other
# scripts of runner6 read. The offer: logs/offers_first.txt (offers6.py).
#   bash rent6.sh <offer> >> logs/rent_cf-528i.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFER=${1:?}; LABEL=${LABEL:-cf-528i}
[ ! -e "$W/box.env" ] || { echo "ABORT: $W/box.env exists"; exit 2; }
date -u +%FT%TZ
echo "$LABEL: offer $OFFER, 2 GPUs of 32 GB or more, disk 1,050 GB (run_brief_c144.md)"
out=$(vastrun-forward --force create instance "$OFFER" --ssh --direct --disk 1050 --label "$LABEL" --image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime 2>&1)
echo "$out" | sed -E "s/('instance_api_key': )'[^']*'/\1'(removed)'/; s/(\"instance_api_key\": )\"[^\"]*\"/\1\"(removed)\"/"
id=$(echo "$out" | grep -o -E "[\"']new_contract[\"']: [0-9]+" | grep -o '[0-9]*$')
[ -n "$id" ] || { echo "ABORT: no new contract"; exit 2; }
echo "contract $id"
printf 'ID=%s\nLABEL=%s\n' "$id" "$LABEL" > "$W/box.env"
ep=$(cd ~/vastrun-kit && uv run python - "$id" <<'PY'
import sys, time
from vastrun_kit import boot, ssh
i = int(sys.argv[1]); t = time.time()
boot.wait_for_boot(i); print(f"boot: running after {time.time() - t:.0f} s", file=sys.stderr)
key = ssh.autodiscover_ssh_pubkey(None); ssh.attach_ssh_key(i, key); print("key attached:", key.split()[-1][:40], file=sys.stderr)
ep = ssh.resolve_ssh_endpoint(i); print("endpoint:", ep, file=sys.stderr)
print("ssh ok:", ssh.wait_for_ssh(*ep), file=sys.stderr)
print(f"ENDPOINT {ep[0]} {ep[1]}")
PY
)
echo "$ep"
read -r _ host port <<< "$(grep '^ENDPOINT ' <<< "$ep" | tail -n 1)"
[ -n "${port:-}" ] || { echo "ABORT: no endpoint of contract $id (box.env has ID and LABEL only)"; exit 2; }
printf 'ID=%s\nLABEL=%s\nB=root@%s\nP=%s\n' "$id" "$LABEL" "$host" "$port" > "$W/box.env"
cat "$W/box.env"
vastrun-rename "$id" "$LABEL" --force
date -u +%FT%TZ
