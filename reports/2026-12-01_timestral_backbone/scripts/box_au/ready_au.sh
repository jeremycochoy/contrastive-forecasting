#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): ready_au.sh of box_at for the box cf-513au (vast 67185863, 2x RTX 5090). Only the box,
# the label and the folder change. The text of ready_au.sh:
# (cf-513at) cf#513, 2026-12-21: ready_as.sh of box_as for cf-513au (run_box_at_heads_brief.md): only the box, the label and the folder change. The text of ready_as.sh: ready_ar.sh of box_ar for cf-513as. The text of ready_ar.sh:
# cf-513aq (the box of the fb32 run). The check of the local copy. In order:
# wait for the end of setup_au.sh (the check folder) and of copy_gift.sh; check_local_copy.py --sha256 (each file of the
# index with the size and the sha256 of the Hub); the md5 of the first 3 batches of the head stream from the local copy
# against the Hub stream (WANT: head_batch_md5_cf-513y.log). At a pass it writes logs/READY_cf-513au and an event line
# (COPY DONE). The last line is READY or a FAIL line.
#   setsid -f nohup bash ready_au.sh >> logs/ready_au.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs; BOX=root@159.48.242.3; PORT=51656; LABEL=cf-513au
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) ready_au: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
WANT="0 fb1e7c9e1e9226b03c05076df6fb8014 1 83dc7dfde797f1309b360955c1f7eaa1 2 9efb1e7762364464f0a3ade1abfa1495"
log "start: wait for the check folder and the end of the copy"
until grep -q "setup_au: end" "$L/setup_au.log" 2> /dev/null; do
  grep -q "setup_au: FAIL" "$L/setup_au.log" 2> /dev/null && { log "FAIL: setup_au.sh failed"; ev "COPY CHECK FAIL $LABEL: setup_au.sh failed"; exit 2; }
  sleep 30
done
end=$(( $(date +%s) + 5 * 3600 ))
until x "grep -q 'copy: end:' /workspace/logs/copy_gift.log" 2> /dev/null; do
  [ "$(date +%s)" -lt "$end" ] || { log "FAIL: no end of the copy after 5 h: $(x 'tail -n 1 /workspace/logs/copy_gift.log')"; exit 2; }
  sleep 60
done
scp -q $O -P "$PORT" "$BOX:/workspace/logs/copy_gift.log" "$L/copy_gift_$LABEL.log"
copy=$(grep -E 'end:' "$L/copy_gift_$LABEL.log" | tail -n 1 | cut -c1-160)
log "copy: $copy"
grep -q "copy: end: rc 0," "$L/copy_gift_$LABEL.log" || { log "FAIL: the copy ended with an error"; ev "COPY CHECK FAIL $LABEL: $copy"; exit 2; }
T=3600 x 'cd /workspace/stage2_check && HF_TOKEN=$(cat /root/.cf513_hf_token) /workspace/hf_venv/bin/python3 check_local_copy.py /workspace/gift code/gift_pretrain_index.json.gz --sha256 --workers 16 2>&1 | grep -v Warning; echo "rc ${PIPESTATUS[0]}"' > "$L/check_local_copy_$LABEL.log" 2>&1
grep -q "local copy: PASS" "$L/check_local_copy_$LABEL.log" || { log "FAIL: the check of the copy: $(tail -n 3 "$L/check_local_copy_$LABEL.log" | paste -sd' ')"; ev "COPY CHECK FAIL $LABEL: check_local_copy.py"; exit 2; }
log "the check of the copy: PASS ($(grep -E '^3\.' "$L/check_local_copy_$LABEL.log" | cut -c1-150))"
got=$(T=600 x 'cd /workspace/stage2_check && OMP_NUM_THREADS=2 timeout 500 python3 -W ignore head_batch_md5.py code --data-root /workspace/gift --batches 3 2>&1 | grep -E "^[0-9] [0-9a-f]{32}" | cut -d" " -f1,2' | paste -sd' ')
echo "$got" > "$L/head_batch_md5_$LABEL.log"
[ "$got" = "$WANT" ] || { log "FAIL: the head stream of the local copy is not that of the Hub: $got"; ev "COPY CHECK FAIL $LABEL: the head stream"; exit 2; }
echo "$(date -u +%FT%TZ) READY: all sha256 = the Hub; the head stream of the local copy = the Hub stream (3 batches)" > "$L/READY_$LABEL"
log "READY: the head stream of the local copy = the Hub stream (3 batches)"
ev "COPY DONE $LABEL: ${copy#*end: }; check_local_copy.py --sha256 PASS ($(grep -E '^3\.' "$L/check_local_copy_$LABEL.log" | cut -d' ' -f2-10)); the first 3 batches of the head stream = the Hub stream"
