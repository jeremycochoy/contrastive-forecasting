#!/bin/bash
# cf#513, 2026-12-23 22:3x UTC: the deferred sha256 check of the local copy of cf-513bj (the disk reads about 150 MB/s, the check of
# ready_bj.sh would take about 1.7 h before the heads). check_local_copy_v2.py --sha256 with 2 workers on the box, the files of the
# plain HTTP part first (the line 3a.), beside the heads. It writes the event SHA256 CHECK cf-513bj at the line 3a. and at the end.
# A slower head: stop the check by PID on the box.
#   setsid -f nohup bash sha256_bj.sh >> logs/sha256_bj.log 2>&1 < /dev/null
set -uo pipefail
L=/home/jupyter/cf_runs/cf-513/runner/box_av/logs; B=root@76.100.228.184; P=23352
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout 120 ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) sha256_bj: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
x 'cd /workspace/stage2_check && (HF_TOKEN=$(cat /root/.cf513_hf_token) setsid -f nohup /workspace/hf_venv/bin/python3 check_local_copy_v2.py /workspace/gift code/gift_pretrain_index.json.gz --sha256 --workers 2 --first part2_dirs.txt > /workspace/logs/sha256_check.log 2>&1 < /dev/null)'
log "started on the box"
seen3a=""
while :; do
  sleep 120
  out=$(x "grep -v Warning /workspace/logs/sha256_check.log | tail -n 40")
  if [ -z "$seen3a" ] && grep -q '^3a\.' <<< "$out"; then seen3a=1; ev "SHA256 CHECK cf-513bj (the plain HTTP part): $(grep '^3a\.' <<< "$out" | cut -c1-200)"; fi
  if grep -q -E '^local copy: (PASS|FAIL)' <<< "$out"; then
    ev "SHA256 CHECK cf-513bj (all files): $(grep -E '^3\. ' <<< "$out" | cut -c1-200); $(grep -E '^local copy:' <<< "$out")"
    break
  fi
  [ -n "$(x "pgrep -f '[c]heck_local_copy_v2.py' | head -n 1")" ] || { ev "SHA256 CHECK cf-513bj: the check ended with no result line: $(tail -n 2 <<< "$out" | paste -sd' ' | cut -c1-200)"; break; }
done
x "cat /workspace/logs/sha256_check.log" > "$L/sha256_check_cf-513bj.log"
log "end"
