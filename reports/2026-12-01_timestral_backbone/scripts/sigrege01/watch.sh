#!/bin/bash
# cf#513, 2026-12-15: the watch of the runner after the crash of elisa. Each 5 min it checks: the phase-2 trainer on
# cf-513ah (a new step line, no Traceback, no EMERGENCY save, supervise.sh alive), the GPU of each box, the elisa pullers
# (the trainer puller of phase 2 and the head pullers). It prints one line and ends at the first anomaly, or at the end
# of a stop puller ("end: the stop is complete"), or after MAX_S s (the heartbeat) with a summary line.
#   bash watch.sh   (the runner starts it in the background and reads its output)
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; MAX_S="${MAX_S:-3300}"; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout 90 ssh -n $O -p 40006 root@182.165.181.89 "$@"; }
log() { echo "$(date -u +%FT%TZ) watch: $*"; }
end=$(( $(date +%s) + MAX_S )); last=""; misses=0
done_before=$(cat "$CF"/rep0_scratch/logs/pull_*k_cf-513*.log "$CF"/recovery_1932/logs/pull_p2_*k_*.log 2> /dev/null | grep -c "end: the stop is complete")
while [ "$(date +%s)" -lt "$end" ]; do
  s=$(xa "R=/workspace/cf513/$P2; grep -E '^\[ *[0-9]+\]' \$R/logs/train.log | tail -n 1 | cut -c1-80; grep -c -E 'Traceback|Error' \$R/logs/train.log; ls \$R/checkpoints | grep -c EMERGENCY; pgrep -c -f '^bash supervise[.]sh'; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits" 2> /dev/null | paste -sd'|')
  IFS='|' read -r step errs emerg sup gpu <<< "$s"
  if [ -z "$s" ]; then
    misses=$((misses + 1)); [ "$misses" -ge 3 ] && { log "ANOMALY: no answer of cf-513ah 3 times"; exit 1; }
  else
    misses=0
    if [ -e "/home/jupyter/cf_runs/cf-513/box_train/$P2/stop" ]; then :; fi
    [ "${errs:-0}" = 0 ] || { log "ANOMALY: the phase-2 train.log has $errs Traceback/Error lines; last step: $step"; exit 1; }
    [ "${emerg:-0}" = 0 ] || { log "ANOMALY: an EMERGENCY save of phase 2"; exit 1; }
    if [ "${sup:-0}" = 0 ]; then
      log "END OR ANOMALY: no supervise.sh of phase 2 on cf-513ah; last step: $step"; exit 1
    fi
    [ "$step" != "$last" ] || { log "ANOMALY: no new step line of phase 2 in 5 min: $step (GPU $gpu %)"; exit 1; }
    last=$step
  fi
  pgrep -f "pull_box_v2[.]sh" > /dev/null || { log "ANOMALY: the puller of the phase-2 trainer is not running"; exit 1; }
  now_done=$(cat "$CF"/rep0_scratch/logs/pull_*k_cf-513*.log "$CF"/recovery_1932/logs/pull_p2_*k_*.log 2> /dev/null | grep -c "end: the stop is complete")
  [ "$now_done" = "$done_before" ] || { log "EVENT: a stop puller ended (complete stops in the logs: $done_before -> $now_done)"; exit 0; }
  sleep 300
done
log "heartbeat: phase 2 $last, GPU ${gpu:-?} %; head pullers running: $(pgrep -c -f 'pull_head_box(_v2)?[.]sh'); trainer puller: $(pgrep -c -f 'pull_box_v2[.]sh')"
