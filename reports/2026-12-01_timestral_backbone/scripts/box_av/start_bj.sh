#!/bin/bash
# cf#513, 2026-12-23: the start of cf-513bj (2 x RTX PRO 6000 WS, 1.2 TB disk, the order of the orchestrator of about 20:24 UTC).
# In order:
#   1. first_steps_box_v2.sh: the SSH key, the first check, the agent token in /root/.cf513_hf_token (md5 checked, never printed),
#      the Hub speed gate;
#   2. the anonymous local copy at once (copy_gift_anon.sh as /workspace/copy_gift.sh, log /workspace/logs/copy_gift.log);
#   3. setup_bj.sh (gcc, the GIFT-Eval seed, setup_base_box.sh, the check folder), then ready_bj.sh (the check of the copy).
#   setsid -f nohup bash start_bj.sh >> logs/start_bj.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
BOX=root@76.100.228.184; PORT=23352; LABEL=cf-513bj; ID=67598362
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${TO:-120}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_bj: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start"
BOX=$BOX PORT=$PORT LABEL=$LABEL ID=$ID TOKEN=/home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt CODE=$CF/code_f2c21236 LOGS=$L \
  bash "$CF/runner/first_steps_box_v2.sh" > "$L/first_steps_box_bj.log" 2>&1
log "first steps: $(tail -n 1 "$L/first_steps_box_bj.log")"
grep -q 'ABORT' "$L/first_steps_box_bj.log" && { ev "BJ START FAIL: $(grep ABORT "$L/first_steps_box_bj.log" | head -n 1)"; exit 2; }
x "mkdir -p /workspace/logs" && scp -q $O -P "$PORT" "$W/copy_gift_anon.sh" "$BOX:/workspace/copy_gift.sh" || { ev "BJ START FAIL: no copy script on the box"; exit 2; }
x "cd /workspace && setsid -f nohup bash /workspace/copy_gift.sh > /workspace/logs/copy_gift.log 2>&1 < /dev/null"
sleep 45
log "copy: $(x 'grep -v -i notice /workspace/logs/copy_gift.log | tail -n 2' | paste -sd' ' | cut -c1-250)"
cd "$W" && setsid -f nohup bash setup_bj.sh >> "$L/setup_bj.log" 2>&1 < /dev/null
cd "$W" && setsid -f nohup bash ready_bj.sh >> "$L/ready_bj.log" 2>&1 < /dev/null
ev "BJ START $LABEL: $(grep -h -E 'hub rate: (PASS|FAIL)' "$L/first_steps_box_bj.log" | tail -n 1 | cut -c22-); $(cut -d';' -f1,3-5 "$L/first_ssh_$LABEL.log" | cut -c22-200); the anonymous copy runs; setup_bj.sh and ready_bj.sh started"
log "end"
