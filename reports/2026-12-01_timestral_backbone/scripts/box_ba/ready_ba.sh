#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md): the check of the local copy of cf-513ba. v2 (12:5x UTC) of ready_ba.sh (= ready_ax.sh of
# box_ax with the box, the port, the label and the folder of cf-513ba). The copy comes from cf-513ax over the local network
# (box/copy_from_ax.sh v3, the 4 conditions of the orchestrator of 12:40 UTC). The order:
#   1. wait for the end of setup_ba.sh (the check folder /workspace/stage2_check);
#   2. the early check, when the copy is synced with the end of the cf-513ax copy (/workspace/logs/COPY_SYNCED), during the check of
#      cf-513ax: check_local_copy.py --sha256 (each file of the index with the size and the sha256 of the Hub; /workspace/hf_venv)
#      and the md5 of the first 3 batches of the head stream from the local copy (WANT: head_batch_md5_cf-513y.log);
#   3. wait for "copy: end:" (the last pass after the READY of cf-513ax); it must be "rc 0" with the count MATCH;
#   4. "files changed in the last pass: 0" and the early check PASS: the checked files are the final files: READY. Else the full
#      check again on the final files (condition 3 of the orchestrator: check_local_copy --sha256 PASS before a trainer reads it).
# At READY: logs/READY_cf-513ba and the event COPY DONE. A failure: the event COPY CHECK FAIL. The last line is READY or a FAIL line.
#   setsid -f nohup bash ready_ba.sh >> logs/ready_ba.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs; BOX=root@76.71.90.228; PORT=33045; LABEL=cf-513ba
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) ready_ba: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
WANT="0 fb1e7c9e1e9226b03c05076df6fb8014 1 83dc7dfde797f1309b360955c1f7eaa1 2 9efb1e7762364464f0a3ade1abfa1495"
check() {  # <tag>: check_local_copy --sha256 and the head stream md5 of the copy as it is now; 0 at PASS
  local tag=$1 got
  x "test -x /workspace/hf_venv/bin/python3" || { log "FAIL ($tag): no /workspace/hf_venv"; return 1; }
  T=3600 x 'cd /workspace/stage2_check && HF_TOKEN=$(cat /root/.cf513_hf_token) /workspace/hf_venv/bin/python3 check_local_copy.py /workspace/gift code/gift_pretrain_index.json.gz --sha256 --workers 16 2>&1 | grep -v Warning; echo "rc ${PIPESTATUS[0]}"' > "$L/check_local_copy_${LABEL}_$tag.log" 2>&1
  grep -q "local copy: PASS" "$L/check_local_copy_${LABEL}_$tag.log" || { log "FAIL ($tag): the check of the copy: $(tail -n 3 "$L/check_local_copy_${LABEL}_$tag.log" | paste -sd' ')"; return 1; }
  log "the check of the copy ($tag): PASS ($(grep -E '^3\.' "$L/check_local_copy_${LABEL}_$tag.log" | cut -c1-150))"
  got=$(T=600 x 'cd /workspace/stage2_check && OMP_NUM_THREADS=2 timeout 500 python3 -W ignore head_batch_md5.py code --data-root /workspace/gift --batches 3 2>&1 | grep -E "^[0-9] [0-9a-f]{32}" | cut -d" " -f1,2' | paste -sd' ')
  echo "$got" > "$L/head_batch_md5_${LABEL}_$tag.log"
  [ "$got" = "$WANT" ] || { log "FAIL ($tag): the head stream of the local copy is not that of the Hub: $got"; return 1; }
  log "the head stream of the local copy = the Hub stream (3 batches) ($tag)"
  cp "$L/check_local_copy_${LABEL}_$tag.log" "$L/check_local_copy_$LABEL.log"; cp "$L/head_batch_md5_${LABEL}_$tag.log" "$L/head_batch_md5_$LABEL.log"
}
log "start (v2): wait for the check folder and the synced copy"
until grep -q "setup_ba: end" "$L/setup_ba.log" 2> /dev/null; do
  grep -q "setup_ba: FAIL" "$L/setup_ba.log" 2> /dev/null && { log "FAIL: setup_ba.sh failed"; ev "COPY CHECK FAIL $LABEL: setup_ba.sh failed"; exit 2; }
  sleep 30
done
end=$(( $(date +%s) + 6 * 3600 ))
until x "test -s /workspace/logs/COPY_SYNCED || grep -q 'copy: end:' /workspace/logs/copy_gift.log" 2> /dev/null; do
  [ "$(date +%s)" -lt "$end" ] || { log "FAIL: no synced copy after 6 h: $(x 'tail -n 1 /workspace/logs/copy_gift.log')"; exit 2; }
  sleep 60
done
log "the copy is synced with the end of the cf-513ax copy ($(x 'cat /workspace/logs/COPY_SYNCED' 2> /dev/null)): the early check"
early=no; check early && early=yes
until x "grep -q 'copy: end:' /workspace/logs/copy_gift.log" 2> /dev/null; do
  [ "$(date +%s)" -lt "$end" ] || { log "FAIL: no end of the copy after 6 h: $(x 'tail -n 1 /workspace/logs/copy_gift.log')"; exit 2; }
  sleep 30
done
scp -q $O -P "$PORT" "$BOX:/workspace/logs/copy_gift.log" "$L/copy_gift_$LABEL.log"
copy=$(grep -E 'copy: end:' "$L/copy_gift_$LABEL.log" | tail -n 1 | cut -c1-260)
log "copy: $copy"
grep -q "copy: end: rc 0," "$L/copy_gift_$LABEL.log" || { log "FAIL: the copy ended with an error"; ev "COPY CHECK FAIL $LABEL: $copy"; exit 2; }
grep -q "MATCH" <<< "$(grep 'files on cf-513ax' "$L/copy_gift_$LABEL.log" | tail -n 1)" || { log "FAIL: the count of files is not a MATCH"; ev "COPY CHECK FAIL $LABEL: count MISMATCH"; exit 2; }
changed=$(grep -o 'files changed in the last pass: [0-9?]*' <<< "$copy" | awk '{print $NF}')
if [ "$early" = yes ] && [ "$changed" = 0 ]; then
  how="the early check PASS (after the sync with the end of the cf-513ax copy) and 0 files changed in the last pass (after the READY of cf-513ax)"
else
  log "the full check again on the final files (early check: $early; files changed in the last pass: ${changed:-?})"
  check final || { ev "COPY CHECK FAIL $LABEL: check_local_copy.py or the head stream (final)"; exit 2; }
  how="the check of the final files PASS (early check: $early; files changed in the last pass: ${changed:-?})"
fi
echo "$(date -u +%FT%TZ) READY: all sha256 = the Hub; the head stream of the local copy = the Hub stream (3 batches); $how" > "$L/READY_$LABEL"
log "READY: $how"
ev "COPY DONE $LABEL: ${copy#*end: }; check_local_copy.py --sha256 PASS ($(grep -E '^3\.' "$L/check_local_copy_$LABEL.log" | cut -d' ' -f2-10)); the first 3 batches of the head stream = the Hub stream; $how"
