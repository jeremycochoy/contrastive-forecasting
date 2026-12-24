#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md, the row of cf-513ba): the local copy of GiftEvalPretrain (revision 6830b624)
# on cf-513ba from cf-513ax over the local network (the same public IP; 700 MB/s with 1 ssh stream, logs/local_net_test.log).
# No Hub read. The token of the Hub is not used here.
# v2 (12:42 UTC): the 4 conditions of the orchestrator (12:40 UTC):
#   (1) only complete files: hf download writes a file to .cache/huggingface/download/*.incomplete and moves it to its final
#       path only when it is complete; the folder .cache is excluded, so a pass copies only complete files.
#   (2) the last pass runs after cf-513ax is READY (its check_local_copy PASS). elisa (ax_ready_ba.sh) writes
#       /workspace/logs/AX_READY on cf-513ba at the READY of cf-513ax. This script reads that file BEFORE a pass.
#   (3) check_local_copy.py --sha256 PASS on cf-513ba (ready_ba.sh) before a trainer reads the copy.
#   (4) if the passes slow the Hub copy of cf-513ax by more than about 20 %, elisa writes /workspace/logs/PAUSE_RSYNC:
#       no pass while that file exists.
# Steps: while the Hub copy of cf-513ax runs, one pass each 30 s. After its "copy: end: rc 0," one more pass, then no
# pass (no load during the sha256 check of cf-513ax) until AX_READY. Then the last pass (size + mtime check), and the
# count of files and the sum of bytes on both sides (MATCH or MISMATCH).
# Note (13:3x UTC): the byte sum of count() used awk "%d", which caps at 2147483647: the count line of 13:29:55 compared the files
# only. Now "%.0f". check_local_copy.py --sha256 (6370 of 6370 files) is the check of the content.
# v3 (12:5x UTC): after the pass that follows the end of the cf-513ax copy, the file /workspace/logs/COPY_SYNCED (ready_ba.sh then
# runs check_local_copy --sha256 during the check of cf-513ax). The last pass logs each changed file (--itemize-changes); the end line
# gives "files changed in the last pass: N". N = 0: the files of the early check are the final files; N > 0: ready_ba.sh checks again.
# The log has the lines of copy_gift.sh ("copy: start", "copy: end: rc N, ...") so that ready_ba.sh can read it.
#   (on cf-513ba) setsid -f nohup bash /workspace/copy_from_ax.sh >> /workspace/logs/copy_gift.log 2>&1 < /dev/null
set -uo pipefail
DEST=/workspace/gift; SRC=/workspace/gift; AX=root@76.71.90.228; AXP=30302; F=/workspace/logs
S="ssh -i /root/.ssh/id_ax -c aes128-gcm@openssh.com -p $AXP -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) copy: $*"; }
rx() { python3 -c "import glob; print(sum(int(open(p).read()) for p in glob.glob('/sys/class/net/*/statistics/rx_bytes')))"; }
count() { find . -path ./.cache -prune -o -type f -printf '%s\n' | awk '{n++; b+=$1} END {printf "%d files, %.0f bytes\n", n, b}'; }
mkdir -p "$DEST" "$F"
start=$(date +%s); rx0=$(rx); n=0; bad=0; after_end=0; paused=0; waiting=0
log "start (v3): rsync from cf-513ax ($AX -p $AXP):$SRC to $DEST over the local network, .cache excluded; last pass after $F/AX_READY"
while :; do
  [ $(( $(date +%s) - start )) -gt 21600 ] && { log "end: rc 3, no READY of cf-513ax after 6 h"; exit 3; }
  if [ -e "$F/PAUSE_RSYNC" ]; then [ "$paused" = 1 ] || log "pause: $F/PAUSE_RSYNC exists"; paused=1; sleep 20; continue; fi
  [ "$paused" = 1 ] && { log "pause end"; paused=0; }
  ready=0; [ -e "$F/AX_READY" ] && ready=1
  ended=$($S -n "$AX" "grep -c 'copy: end: rc 0,' /workspace/logs/copy_gift.log" 2> /dev/null); ended=${ended:-0}
  if [ "$ready" = 0 ] && [ "$ended" -ge 1 ] && [ "$after_end" = 1 ]; then
    [ "$waiting" = 1 ] || log "wait: the copy of cf-513ax ended; no pass until $F/AX_READY"; waiting=1; sleep 30; continue
  fi
  n=$((n + 1))
  if [ "$ready" = 1 ]; then
    rsync -a --whole-file --exclude='/.cache/' --itemize-changes -e "$S" "$AX:$SRC/" "$DEST/" > /tmp/rsync_pass.log 2>&1; rc=$?
    changed=$(grep -c '^>f' /tmp/rsync_pass.log); grep '^>f' /tmp/rsync_pass.log | head -n 20 | sed 's/^/  last pass: /'
  else
    rsync -a --whole-file --exclude='/.cache/' -e "$S" "$AX:$SRC/" "$DEST/" > /tmp/rsync_pass.log 2>&1; rc=$?
  fi
  now=$(date +%s)
  log "pass $n (cf-513ax: copy ended $ended, READY $ready): rsync rc $rc, $(du -sBG "$DEST" | cut -f1) in $DEST, $(( ($(rx) - rx0) / (now - start + 1) / 1000000 )) MB/s since the start$( [ "$rc" = 0 ] || echo "; $(tail -n 2 /tmp/rsync_pass.log | paste -sd' ' | cut -c1-200)")"
  [ "$rc" = 0 ] || bad=$((bad + 1))
  [ "$bad" -ge 20 ] && { log "end: rc 2, 20 rsync passes failed"; exit 2; }
  if [ "$ended" -ge 1 ] && [ "$rc" = 0 ] && [ "$after_end" = 0 ]; then
    after_end=1; date -u +%FT%TZ > "$F/COPY_SYNCED"; log "synced: this pass followed the end of the cf-513ax copy ($F/COPY_SYNCED)"
  fi
  [ "$ready" = 1 ] && [ "$rc" = 0 ] && break
  sleep 30
done
a=$($S -n "$AX" "cd $SRC && $(declare -f count); count" 2> /dev/null); b=$(cd "$DEST" && count)
took=$(( $(date +%s) - start ))
if [ -n "$a" ] && [ "$a" = "$b" ]; then same=MATCH; rc=0; else same=MISMATCH; rc=4; fi
log "files on cf-513ax: $a; on cf-513ba: $b: $same"
log "end: rc $rc, $(du -sB1000000000 "$DEST" | cut -f1) GB in $((took / 60)) min, $(( ($(rx) - rx0) / took / 1000000 )) MB/s in the mean (from cf-513ax over the local network, $n rsync passes); files changed in the last pass: ${changed:-?}"
exit "$rc"
