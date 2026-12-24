#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md, box table row cf-513az): the copy of GiftEvalPretrain (revision 6830b624) to
# /workspace/gift of cf-513az, from the Hub with our agent token, after 12:45 UTC (the copy of cf-513av uses the same
# token up to then). In order:
#   1. wait for 12:45:00 UTC and for the line "copy: end:" in /workspace/logs/copy_gift.log of cf-513av (read only); at
#      13:00 UTC with no end there, an event line, and the copy starts all the same;
#   2. the Hub rate gate of first_steps_box_v2.sh (hub_rate.sh, the token of the box, MIN 80 MB/s): logged, not a stop;
#   3. copy_gift.sh of the report scripts (hf download, Xet high-performance mode, 8 workers, 5 tries) on the box with
#      setsid: /workspace/logs/copy_gift.log. ready_az.sh waits for its end.
#   setsid -f nohup bash copy_at_az.sh >> logs/copy_at_az.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; L=$W/logs; BOX=root@173.33.226.238; PORT=22789; LABEL=cf-513az
S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) copy_at_az: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
t45=$(date -u -d "2026-12-22 12:45:00" +%s); t60=$(date -u -d "2026-12-22 13:00:00" +%s)
log "start: wait for 12:45:00 UTC and the end of the cf-513av copy"
while :; do
  now=$(date +%s)
  avend=$(timeout 60 ssh -n $O -p 37502 root@70.78.140.110 "grep -m1 'copy: end:' /workspace/logs/copy_gift.log" 2> /dev/null)
  if [ "$now" -ge "$t45" ] && [ -n "$avend" ]; then log "cf-513av copy: $avend"; break; fi
  if [ "$now" -ge "$t60" ]; then ev "COPY START $LABEL: 13:00 UTC and no end of the cf-513av copy (last: $(timeout 60 ssh -n $O -p 37502 root@70.78.140.110 'tail -n 1 /workspace/logs/copy_gift.log' 2> /dev/null | cut -c1-120)): the copy starts all the same"; break; fi
  sleep 30
done
BOX=$BOX BOX_PORT=$PORT INDEX=$CF/code_f2c21236/gift_pretrain_index.json.gz MIN=80 timeout 700 bash "$S/sigrege01/hub_rate.sh" > "$L/hub_rate_$LABEL.log" 2>&1
log "Hub rate gate: $(tail -n 2 "$L/hub_rate_$LABEL.log" | paste -sd' ')"
timeout 60 scp -q $O -P "$PORT" "$S/box/copy_gift.sh" "$BOX:/workspace/copy_gift.sh" || { log "FAIL: no scp of copy_gift.sh"; ev "COPY START FAIL $LABEL: no scp"; exit 2; }
timeout 60 ssh -n $O -p "$PORT" "$BOX" "mkdir -p /workspace/logs; [ -e /workspace/logs/copy_gift.log ] && mv /workspace/logs/copy_gift.log /workspace/logs/copy_gift.log.old.\$(date +%s); setsid -f nohup bash /workspace/copy_gift.sh > /workspace/logs/copy_gift.log 2>&1 < /dev/null; sleep 20; head -n 3 /workspace/logs/copy_gift.log" > "$L/copy_start_$LABEL.log" 2>&1
ev "COPY START $LABEL: copy_gift.sh (agent token) to /workspace/gift, revision 6830b624; $(head -n 1 "$L/copy_start_$LABEL.log" | cut -c1-160)"
log "end"
