#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 12:35 UTC: the Hub CDN answers 504 to some range reads since about 12:00
# UTC, wait with no restart): each 5 min, the last step of the GRU trainer on cf-513bc (its newest losses CSV) and of the [C0 seed 2]
# 80k head on cf-513be, the lines with 504 and the replaced chunks ("a chunk failed, retry": a new chunk after 20 failed reads of one
# range) since the last start of each job. Events: HUB BACK when the GRU makes 100 steps or more in 5 min (once), STALL AT 15:00
# when it does not move by 15:00 UTC (once). It ends when the GRU passes step 55,500 (its 55k save).
#   setsid -f nohup bash hub_watch_av.sh >> logs/hub_watch_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
C0=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) hub_watch: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
back=""; late=""; prev=""
while :; do
  g=$(timeout 60 ssh -n $O -p 41568 root@31.13.216.156 "R=/workspace/cf513/$A6; C=\$(ls -t \$R/checkpoints/${A6}_r*_losses.csv | head -n 1); s=\$(tail -n 1 \$C | cut -d, -f1); s=\${s:-0}; m=\$(grep -n '^resumed ' \$R/logs/train.log | tail -n 1 | cut -d: -f1); t=\$(tail -n +\$m \$R/logs/train.log); echo \"\${C##*_ab06_gru_} \$s \$(grep -c 504 <<< \"\$t\") \$(grep -c 'a chunk failed, retry' <<< \"\$t\")\"")
  c=$(timeout 60 ssh -n $O -p 33917 root@204.244.133.155 "f=\$(ls -t /workspace/cf513/$C0/heads/checkpoints/*_losses.csv | head -n 1); h=/workspace/cf513/$C0/logs/head_80k.log; echo \"\$(tail -n 1 \$f | cut -d, -f1) \$(grep -c 504 \$h) \$(grep -c 'a chunk failed, retry' \$h)\"")
  read -r gcsv gstep g504 gchunk <<< "$g"; read -r cstep c504 cchunk <<< "$c"
  log "GRU ($gcsv): step ${gstep:-none}, 504 lines $g504, replaced chunks $gchunk | C0 head: step $cstep, 504 lines $c504, replaced chunks $cchunk"
  if [ -z "$back" ] && [ -n "$prev" ] && [ "${gstep:-0}" -ge $(( prev + 100 )) ] 2> /dev/null; then
    back=1; ev "HUB BACK: the GRU on cf-513bc moves again (step $gstep, $gcsv, from the 50k save), replaced chunks $gchunk. C0 head step $cstep, replaced chunks $cchunk"
  fi
  if [ -z "$back" ] && [ -z "$late" ] && [ "$(date -u +%H%M)" -ge 1500 ]; then
    late=1; ev "STALL AT 15:00: the GRU on cf-513bc at step ${gstep:-none} ($gcsv), 504 lines $g504"
  fi
  prev=${gstep:-0}
  [ "${gstep:-0}" -ge 55500 ] 2> /dev/null && { log "the GRU passed 55,500: end"; exit 0; }
  sleep 300
done
