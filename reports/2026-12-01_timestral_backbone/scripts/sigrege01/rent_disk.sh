# Rent one 1-GPU offer of MACHINE with a disk of DISK_GB (rent_box.sh with provision_disk.py). It stops when an instance with the label exists.
#   MACHINE=<machine id> LABEL=<label> [DISK_GB=1200] [MAX_TOTAL=1.0] [MAX_DL=0.003] [NG=<GPU count, 1>] bash rent_disk.sh
MACHINE="${MACHINE:?}"; LABEL="${LABEL:?}"; DISK_GB="${DISK_GB:-1200}"; MAX_TOTAL="${MAX_TOTAL:-1.0}"; MAX_DL="${MAX_DL:-0.003}"; NG="${NG:-1}"
IMAGE=pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime; PY=/home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python
cd /home/jupyter/contrastive-forecasting || exit 2
have=$(vastrun-status --json 2>/dev/null | python3 -c "import json,sys; print(sum(1 for r in json.load(sys.stdin) if r.get('label')=='$LABEL'))")
[ "$have" = 0 ] || { echo "an instance with the label $LABEL exists (or no status: '$have'): stop"; exit 0; }
oid=$($PY -c "
from vastrun_kit import vastai_cli
p = vastai_cli.run_vastai_raw(['search', 'offers', 'machine_id=$MACHINE', '--storage', '$DISK_GB', '--limit', '1000'])
rows = p[0] if (p and isinstance(p[0], list)) else p
ok = [r for r in rows if r.get('num_gpus') == $NG and r.get('rentable') and r['dph_total'] <= $MAX_TOTAL and (r.get('inet_down_cost') or 0) <= $MAX_DL and (r.get('disk_space') or 0) >= $DISK_GB]
print(ok[0]['id'] if ok else '')")
[ -n "$oid" ] || { echo "$(date -u +%T) no offer of machine $MACHINE within the limits"; exit 1; }
echo "$(date -u +%FT%TZ) offer $oid, disk $DISK_GB GB"
VASTRUN_OFFER_HINT="machine_id=$MACHINE" timeout 900 $PY /home/jupyter/cf_runs/cf-513/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/box/provision_disk.py $DISK_GB $oid --label $LABEL --image $IMAGE 2>&1 | tail -14
