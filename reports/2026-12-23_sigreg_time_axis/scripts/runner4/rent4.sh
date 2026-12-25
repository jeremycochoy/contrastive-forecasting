#!/bin/bash
# cf#528 4 runs (run_brief_4runs.md): rent the 4-GPU box cf-528e, as cf-528d of run 3b (runner3b/RUNNER_NOTES.md):
# vastrun-forward (vastrun-kit#45 is open: vastrun-provision has --disk 60 only), then the kit functions boot.wait_for_boot,
# ssh.attach_ssh_key and ssh.wait_for_ssh, then vastrun-rename. The offer: logs/offers_4gpu_all.txt (offers4.py).
#   bash rent4.sh <offer> >> logs/rent_cf-528e.log 2>&1
set -uo pipefail
OFFER=${1:?}; LABEL=${LABEL:-cf-528e}
date -u +%FT%TZ
echo "$LABEL: offer $OFFER, 4 GPUs of 32 GB or more, disk 1,050 GB (run_brief_4runs.md)"
out=$(vastrun-forward --force create instance "$OFFER" --ssh --direct --disk 1050 --label "$LABEL" --image pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime 2>&1)
echo "$out" | sed -E "s/('instance_api_key': )'[^']*'/\1'(removed)'/; s/(\"instance_api_key\": )\"[^\"]*\"/\1\"(removed)\"/"
id=$(echo "$out" | grep -o -E "[\"']new_contract[\"']: [0-9]+" | grep -o '[0-9]*$')
[ -n "$id" ] || { echo "ABORT: no new contract"; exit 2; }
echo "contract $id"
cd ~/vastrun-kit && uv run python - "$id" <<'PY'
import sys, time
from vastrun_kit import boot, ssh
i = int(sys.argv[1]); t = time.time()
boot.wait_for_boot(i); print(f"boot: running after {time.time() - t:.0f} s")
key = ssh.autodiscover_ssh_pubkey(None); ssh.attach_ssh_key(i, key); print("key attached:", key.split()[-1][:40])
ep = ssh.resolve_ssh_endpoint(i); print("endpoint:", ep)
print("ssh ok:", ssh.wait_for_ssh(*ep))
PY
vastrun-rename "$id" "$LABEL" --force
date -u +%FT%TZ
