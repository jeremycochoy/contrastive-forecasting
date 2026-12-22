#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md; condition (2) of the orchestrator, 12:40 UTC): at the READY of cf-513ax (its
# check_local_copy PASS: runner/box_ax/logs/READY_cf-513ax with READY, or a "COPY DONE cf-513ax" line in its events.log),
# write /workspace/logs/AX_READY on cf-513ba. Then copy_from_ax.sh makes its last pass. One event line.
#   setsid -f nohup bash ax_ready_ba.sh >> logs/ax_ready_ba.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_ba; L=$W/logs; AXL=/home/jupyter/cf_runs/cf-513/runner/box_ax/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) ax_ready_ba: $*"; }
log "start: wait for the READY of cf-513ax"
until grep -q READY "$AXL/READY_cf-513ax" 2> /dev/null || grep -q "COPY DONE cf-513ax" "$AXL/events.log" 2> /dev/null; do sleep 30; done
log "cf-513ax READY: $(cat "$AXL/READY_cf-513ax" 2> /dev/null | cut -c1-160); $(grep "COPY DONE cf-513ax" "$AXL/events.log" 2> /dev/null | tail -n 1 | cut -c1-160)"
for i in 1 2 3 4 5; do timeout 60 ssh -n $O -p 33045 root@76.71.90.228 "date -u +%FT%TZ > /workspace/logs/AX_READY" && break; sleep 20; done
timeout 60 ssh -n $O -p 33045 root@76.71.90.228 "test -s /workspace/logs/AX_READY" && log "AX_READY written on cf-513ba" || { log "FAIL: no AX_READY on cf-513ba"; exit 2; }
echo "$(date -u +%FT%TZ) AX READY: AX_READY written on cf-513ba (the last rsync pass starts)" >> "$L/events.log"
