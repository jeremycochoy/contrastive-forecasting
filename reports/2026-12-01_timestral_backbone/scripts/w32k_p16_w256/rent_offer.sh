#!/bin/bash
# cf#513, 2026-12-17: rent one offer by its id (rent_disk.sh of the runner, for an offer id): the offer must exist with NG
# GPUs, at most MAX_TOTAL USD/h and MAX_DL USD/GB, a disk of DISK_GB. It stops when an instance with the label exists.
#   OFFER=<offer id, or any: the first offer of the machine within the limits> MACHINE=<machine id> LABEL=<label> [DISK_GB=1200] [MAX_TOTAL=1.8] [MAX_DL=0.003] [NG=2] bash rent_offer.sh
OFFER="${OFFER:?}"; MACHINE="${MACHINE:?}"; LABEL="${LABEL:?}"; DISK_GB="${DISK_GB:-1200}"; MAX_TOTAL="${MAX_TOTAL:-1.8}"; MAX_DL="${MAX_DL:-0.003}"; NG="${NG:-2}"
IMAGE=pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime; PY=/home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python
cd /home/jupyter/contrastive-forecasting || exit 2
have=$(vastrun-status --json 2>/dev/null | python3 -c "import json,sys; print(sum(1 for r in json.load(sys.stdin) if r.get('label')=='$LABEL'))")
[ "$have" = 0 ] || { echo "an instance with the label $LABEL exists (or no status: '$have'): stop"; exit 0; }
ok=$($PY -c "
from vastrun_kit import vastai_cli
p = vastai_cli.run_vastai_raw(['search', 'offers', 'machine_id=$MACHINE', '--storage', '$DISK_GB', '--limit', '1000'])
rows = p[0] if (p and isinstance(p[0], list)) else p
ok = [r for r in rows if ('$OFFER' == 'any' or r['id'] == int('0$OFFER' if '$OFFER' != 'any' else 0)) and r.get('num_gpus') == $NG and r.get('rentable') and r['dph_total'] <= $MAX_TOTAL and (r.get('inet_down_cost') or 0) <= $MAX_DL and (r.get('disk_space') or 0) >= $DISK_GB]
print(f\"{ok[0]['id']} {ok[0]['gpu_name']} x{ok[0]['num_gpus']} {ok[0]['dph_total']:.3f} USD/h rel {ok[0].get('reliability2'):.3f} dl {ok[0].get('inet_down_cost')}\" if ok else '')")
[ -n "$ok" ] || { echo "$(date -u +%T) offer $OFFER of machine $MACHINE: not there within the limits"; exit 1; }
OFFER=${ok%% *}   # OFFER=any: the first offer of the machine within the limits
echo "$(date -u +%FT%TZ) offer $ok, disk $DISK_GB GB"
VASTRUN_OFFER_HINT="machine_id=$MACHINE" timeout 900 $PY /home/jupyter/cf_runs/cf-513/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box/provision_disk.py $DISK_GB $OFFER --label $LABEL --image $IMAGE 2>&1 | tail -14
