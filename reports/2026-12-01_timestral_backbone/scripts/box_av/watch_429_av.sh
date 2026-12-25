#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 16:10 UTC: watch the 429 count of the [L9] trainer, token 2 serves it and
# the [F+Lrep] 40k head): each 10 min, the lines with 429 since the last resume of the [L9] trainer (cf-513be, token 2) and of the GRU
# trainer (cf-513bi, the agent token). The event 429 GROWS when a count grows by 50 or more in 10 min. It ends when both trainers end.
#   setsid -f nohup bash watch_429_av.sh >> logs/watch_429_av.log 2>&1 < /dev/null
set -uo pipefail
L=/home/jupyter/cf_runs/cf-513/runner/box_av/logs
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) watch_429: $*"; }
count() {  # port target run: "<429 lines since the last resume> <ended 0|1>"
  timeout 60 ssh -n $O -p "$1" "$2" "R=/workspace/cf513/$3/logs; m=\$(grep -n '^resumed ' \$R/train.log | tail -n 1 | cut -d: -f1); echo \"\$(tail -n +\${m:-1} \$R/train.log | grep -c ' 429') \$(grep -c 'stop file, end' \$R/supervise.log)\""
}
pl9=""; pa6=""
while :; do
  read -r l9 e9 <<< "$(count 33917 root@204.244.133.155 $L9)"; read -r a6 ea <<< "$(count 41004 root@174.78.228.101 $A6)"
  log "[L9] on cf-513be: ${l9:-?} lines with 429 (ended ${e9:-?}) | GRU on cf-513bi: ${a6:-?} (ended ${ea:-?})"
  [ -n "$pl9" ] && [ "${l9:-0}" -ge $(( pl9 + 50 )) ] 2> /dev/null && echo "$(date -u +%FT%TZ) 429 GROWS [L9] on cf-513be (token 2): $pl9 -> $l9 lines with 429 in 10 min" >> "$L/events.log"
  [ -n "$pa6" ] && [ "${a6:-0}" -ge $(( pa6 + 50 )) ] 2> /dev/null && echo "$(date -u +%FT%TZ) 429 GROWS GRU on cf-513bi (agent token): $pa6 -> $a6 lines with 429 in 10 min" >> "$L/events.log"
  pl9=${l9:-$pl9}; pa6=${a6:-$pa6}
  [ "${e9:-0}" -ge 1 ] 2> /dev/null && [ "${ea:-0}" -ge 1 ] 2> /dev/null && { log "both trainers ended: end"; exit 0; }
  sleep 600
done
