#!/bin/bash
# Rent ONE 1-GPU box of a machine with vastrun-provision, for cf#513. This is rent_box.sh of #425
# (hp64/box/rent_box.sh) with one change: the check of the label reads vastrun-status --json (the
# kit), not the raw vastai command. The 1-GPU offer ids of a multi-GPU host change between searches,
# so each try reads the current id (the search of the kit, with machine_id=<id>) and provisions it
# at once. It stops at the first try that is not 'no longer available', and before each try when an
# instance with the label exists (never two boxes). It refuses an offer whose end date is less than
# MIN_DAYS away, whose driver supports less than CUDA MIN_CUDA (the image is torch 2.9.1+cu130), or
# whose download cost is more than MAX_DL_COST USD/GB.
#   MACHINE=<machine id> LABEL=<label> bash rent_box.sh
set -uo pipefail
MACHINE="${MACHINE:?}"; LABEL="${LABEL:?}"; TRIES="${TRIES:-12}"; MIN_DAYS="${MIN_DAYS:-4}"
MIN_CUDA="${MIN_CUDA:-13.0}"; MAX_DL_COST="${MAX_DL_COST:-0.01}"
IMAGE=pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime
PY=/home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python
cd /home/jupyter/contrastive-forecasting || exit 2   # the folder of .vastrun.toml
for i in $(seq 1 "$TRIES"); do
  have=$(vastrun-status --json 2>/dev/null | python3 -c "import json,sys; print(sum(1 for r in json.load(sys.stdin) if r.get('label')=='$LABEL'))")
  [ "$have" = 0 ] || { echo "$(date -u +%T) an instance with the label $LABEL exists (or no status: '$have'): stop"; exit 0; }
  oid=$($PY -c "
import time
from vastrun_kit import vastai_cli
p = vastai_cli.run_vastai_raw(['search', 'offers', 'machine_id=$MACHINE', '--limit', '10000'])
rows = p[0] if (p and isinstance(p[0], list)) else p
ids = [r['id'] for r in rows if r.get('num_gpus') == 1 and r.get('rentable')
       and (r.get('end_date') or 0) > time.time() + $MIN_DAYS * 86400
       and float(r.get('cuda_max_good') or 0) >= $MIN_CUDA
       and float(r.get('inet_down_cost') or 0) <= $MAX_DL_COST]
print(ids[0] if ids else '')")
  [ -n "$oid" ] || { echo "$(date -u +%T) try $i: no 1-GPU offer of machine $MACHINE (end date $MIN_DAYS days away, CUDA $MIN_CUDA, download cost $MAX_DL_COST USD/GB)"; sleep 20; continue; }
  echo "$(date -u +%T) try $i: offer $oid"
  out=$(VASTRUN_OFFER_HINT="machine_id=$MACHINE" timeout 900 vastrun-provision "$oid" --label "$LABEL" --image "$IMAGE" 2>&1)
  echo "$out" | tail -n 15
  echo "$out" | grep -q 'no longer available' || exit 0
  sleep 15
done
echo "$(date -u +%T) no rental after $TRIES tries"
