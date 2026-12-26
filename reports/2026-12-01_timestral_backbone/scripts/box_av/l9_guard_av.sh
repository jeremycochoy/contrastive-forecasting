#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 16:25 UTC): token 2 serves the [L9] trainer (cf-513be) and the [F+Lrep] 40k
# head (cf-513bc). Each 5 min this script reads the last step of the [L9] trainer (its newest losses CSV). If [L9] makes under 1.5
# steps/s over the last 30 min, it pauses the head (SIGSTOP to its python process: no more Hub reads) and writes the event L9 GUARD
# PAUSE. When the [L9] trainer ends (supervise.log "stop file, end" after its 130k save), it resumes the head (SIGCONT) and ends.
#   setsid -f nohup bash l9_guard_av.sh >> logs/l9_guard_av.log 2>&1 < /dev/null
set -uo pipefail
L=/home/jupyter/cf_runs/cf-513/runner/box_av/logs
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
BE="-p 33917 root@204.244.133.155"; BC="-p 41568 root@31.13.216.156"
log() { echo "$(date -u +%FT%TZ) l9_guard: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
declare -a T S; paused=""
while :; do
  st=$(timeout 60 ssh -n $O $BE "R=/workspace/cf513/$L9; C=\$(ls -t \$R/checkpoints/${L9}_r*_losses.csv | head -n 1); s=\$(tail -n 1 \$C | cut -d, -f1); echo \"\${s:-0} \$(grep -c 'stop file, end' \$R/logs/supervise.log)\"")
  read -r step ended <<< "$st"
  now=$(date +%s); T+=("$now"); S+=("${step:-0}")
  if [ "${ended:-0}" -ge 1 ] 2> /dev/null; then
    if [ -n "$paused" ]; then
      timeout 60 ssh -n $O $BC "kill -CONT $paused" && ev "L9 GUARD RESUME: the [L9] trainer ended, the [F+Lrep] 40k head on cf-513bc goes on (SIGCONT to PID $paused)"
    fi
    log "the [L9] trainer ended: end"; exit 0
  fi
  # the rate over the last 30 min: the oldest sample of at least 30 min ago
  rate=""
  for i in "${!T[@]}"; do
    if [ $(( now - T[i] )) -ge 1800 ]; then rate=$(python3 -c "print(f'{(${S[-1]} - ${S[i]}) / ($now - ${T[i]}):.2f}')"); fi
  done
  log "[L9] step ${step:-?}, the rate over 30 min: ${rate:-not yet}, the head paused: ${paused:-no}"
  if [ -z "$paused" ] && [ -n "$rate" ] && python3 -c "import sys; sys.exit(0 if $rate < 1.5 else 1)"; then
    pid=$(timeout 60 ssh -n $O $BC "pgrep -f 'python3 .*(head_lookahead|train_head)[.]py .*$R1' | head -n 1")
    if [ -n "$pid" ] && timeout 60 ssh -n $O $BC "kill -STOP $pid"; then
      paused=$pid; ev "L9 GUARD PAUSE: [L9] at $rate steps/s over 30 min (under 1.5): the [F+Lrep] 40k head on cf-513bc paused (SIGSTOP to PID $pid) until the [L9] end"
    fi
  fi
  sleep 300
done
