#!/bin/bash
# cf#528 run 3c (wait_5k.sh of runs 3 and 3b): wait (on elisa) until the early check can run: the elisa copy of the losses CSV has the step 5,000, and the 1k and
# 5k saves are on elisa with their md5 record (pull.sh). It ends early on an ALARM, ABORT or FAILED line of the box events.log
# or of logs/events_elisa.log, or after MAX seconds (3300). The last line says why.
#   bash wait_5k.sh [MAX]
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k
B=root@91.226.144.238; P=40322; H=/workspace/cf528/$RUN; D=/home/jupyter/cf_runs/cf-528/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
MAX=${1:-3300}; end=$(( $(date +%s) + MAX ))
while :; do
  bad=$( { timeout 60 ssh -n $O -p "$P" "$B" "grep -h -E 'ALARM|ABORT|FAILED' $H/logs/events.log 2> /dev/null" || true; grep -h -E 'ALARM|ABORT|FAILED' "$W/logs/events_elisa.log" 2> /dev/null; } | head -n 3)
  [ -n "$bad" ] && { echo "$(date -u +%FT%TZ) STOP: $bad"; exit 1; }
  step=$(tail -n 1 "$D/checkpoints/${RUN}_losses.csv" 2> /dev/null | cut -d, -f1)
  k1=$(grep -c -F "checkpoints/${RUN}_1k.pth" "$D/md5_record.tsv" 2> /dev/null); k5=$(grep -c -F "checkpoints/${RUN}_5k.pth" "$D/md5_record.tsv" 2> /dev/null)
  if [ "${step:-0}" -ge 5000 ] 2> /dev/null && [ "${k1:-0}" -ge 1 ] && [ "${k5:-0}" -ge 1 ]; then
    echo "$(date -u +%FT%TZ) READY: the elisa CSV at step $step, the 1k and 5k saves on elisa"; exit 0
  fi
  [ "$(date +%s)" -lt "$end" ] || { echo "$(date -u +%FT%TZ) TIMEOUT: the elisa CSV at step ${step:-none}, 1k save $k1, 5k save $k5"; exit 2; }
  sleep 60
done
