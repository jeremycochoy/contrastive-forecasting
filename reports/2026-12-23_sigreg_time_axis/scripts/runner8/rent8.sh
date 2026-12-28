#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md, "The box"): rent the on-demand box of the run, one RTX 5090. rent7.sh of runner7 with
# BID ondemand only (the brief: "on demand"), the label cf-528n by default and the texts of runner8. As rent7.sh: vastrun-forward
# (vastrun-kit#45 is open: vastrun-provision has no disk option) create instance <offer> --disk 100, then the kit functions
# boot.wait_for_boot, ssh.attach_ssh_key and ssh.wait_for_ssh, then vastrun-rename --force (it writes the owner marker of the
# kit: vastrun-destroy reads it). It writes box.env (ID, LABEL, B, P), which the other scripts of runner8 read. The offer:
# logs/offers_<n>.txt (offers8.py).
#   [LABEL=<label>] bash rent8.sh <offer> >> logs/rent_<label>.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFER=${1:?}; LABEL=${LABEL:-cf-528n}
[ ! -e "$W/box.env" ] || { echo "ABORT: $W/box.env exists"; exit 2; }
date -u +%FT%TZ
echo "$LABEL: offer $OFFER, 1 x RTX 5090, on demand, disk 100 GB (run_brief_lambda100.md)"
out=$(vastrun-forward --force create instance "$OFFER" --ssh --direct --disk 100 --label "$LABEL" --image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime 2>&1)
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
