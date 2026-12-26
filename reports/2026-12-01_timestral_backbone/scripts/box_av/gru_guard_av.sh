#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 08:20 UTC): the row 10 head on cf-513bc and the GRU trainer (row 6) on
# cf-513bb read the Hub with the same agent token. Each 5 min this script reads the rate of the GRU trainer (the median of the
# steps/s of the last 10 log lines of train.log, 2,000 steps). If it is below 1.10 steps/s, it pauses the head on cf-513bc (SIGSTOP to
# its python process: no more Hub reads, the GPU memory stays) and writes the event GRU GUARD PAUSE. The runner resumes the head
# (SIGCONT) when the orchestrator says so. The script ends when the head on cf-513bc ends or after the pause.
#   setsid -f nohup bash gru_guard_av.sh >> logs/gru_guard_av.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; L=$CF/runner/box_av/logs
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
A10=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
BB="-p 35977 root@70.69.196.44"; BC="-p 41568 root@31.13.216.156"
log() { echo "$(date -u +%FT%TZ) gru_guard: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: the limit 1.10 steps/s"
while :; do
  rate=$(timeout 60 ssh -n $O $BB "grep -E '^\[ *[0-9]+\]' /workspace/cf513/$A6/logs/train.log | tail -n 10 | grep -o '[0-9.]* steps/s' | awk '{print \$1}' | sort -n | awk '{a[NR]=\$1} END {print (NR % 2) ? a[(NR+1)/2] : (a[NR/2] + a[NR/2+1]) / 2}'")
  pid=$(timeout 60 ssh -n $O $BC "pgrep -f 'python3 .*(head_lookahead|train_head)[.]py .*$A10' | head -n 1")
  [ -n "$pid" ] || { log "no head of row 10 on cf-513bc: end"; exit 0; }
  log "GRU rate $rate steps/s, the bc head PID $pid"
  if [ -n "$rate" ] && awk -v r="$rate" 'BEGIN {exit !(r < 1.10)}'; then
    timeout 60 ssh -n $O $BC "kill -STOP $pid" && ev "GRU GUARD PAUSE: the GRU trainer at $rate steps/s (below 1.10): the row 10 head on cf-513bc paused (SIGSTOP to PID $pid)"
    exit 0
  fi
  sleep 300
done
