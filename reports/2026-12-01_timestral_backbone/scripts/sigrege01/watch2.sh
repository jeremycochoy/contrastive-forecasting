#!/bin/bash
# cf#513, 2026-12-16: the watch of the runner while the phase-2 80k head and its 3 scores run on cf-513ah. Each 5 min it
# checks: an answer of the box (key_heal.sh first), a new step line of the head (or, after heads/80k.done, a new line of
# score_loop.log), no Traceback in the head log, a running follow_heads.sh or score_loop.sh. It prints one line and ends
# at the first anomaly, at an event (heads/80k.done, a new STOP line of the score loop, the end of the elisa puller of the
# stop), or after MAX_S s (the heartbeat) with a summary line.
#   bash watch2.sh   (the runner starts it in the background and reads its output)
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; MAX_S="${MAX_S:-3300}"; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; R=/workspace/cf513/$P2
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout 90 ssh -n $O -p 40006 root@182.165.181.89 "$@"; }
log() { echo "$(date -u +%FT%TZ) watch2: $*"; }
end=$(( $(date +%s) + MAX_S )); last=""; misses=0
state() { xa "[ -s $R/heads/80k.done ] && echo done || echo training; grep -E '^\[ *[0-9]+\]' $R/logs/head_80k.log | tail -n 1 | cut -c1-70; \
  grep -c Traceback $R/logs/head_80k.log; grep -c 'STOP 80k' $R/logs/score_loop.log; tail -n 1 $R/logs/score_loop.log | cut -c1-90; \
  pgrep -c -f '^bash (follow_heads|score_loop)[.]sh'; f=\$(ls -t $R/eval/80k/*/score.log 2> /dev/null | head -n 1); \
  [ -n \"\$f\" ] && echo \"\$(basename \$(dirname \$f)) \$(wc -l < \$f)\" || echo none" 2> /dev/null | paste -sd'|'; }
IFS='|' read -r done0 _ _ stops0 _ _ _ <<< "$(state)"
puller_end0=$(grep -c "end: the stop is complete" "$CF/recovery_1932/logs/pull_p2_80k_cf-513ah.log" 2> /dev/null)
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 300
  BOX=root@182.165.181.89 PORT=40006 bash "$CF/runner/key_heal.sh" > /dev/null 2>&1 || true
  s=$(state)
  if [ -z "$s" ]; then misses=$((misses + 1)); [ "$misses" -ge 3 ] && { log "ANOMALY: no answer of cf-513ah 3 times"; exit 1; }; continue; fi
  misses=0
  IFS='|' read -r d step tb stops sline loops slog <<< "$s"
  [ "${tb:-0}" = 0 ] || { log "ANOMALY: a Traceback in head_80k.log; last step: $step"; exit 1; }
  [ "${loops:-0}" -ge 1 ] || { log "ANOMALY: no follow_heads.sh and no score_loop.sh on cf-513ah ($d, $step, $sline)"; exit 1; }
  [ "$d" = "$done0" ] || { log "EVENT: the head is done (heads/80k.done); last step: $step"; exit 0; }
  [ "$stops" = "$stops0" ] || { log "EVENT: a score of 80k is done: $sline"; exit 0; }
  [ "$(grep -c "end: the stop is complete" "$CF/recovery_1932/logs/pull_p2_80k_cf-513ah.log" 2> /dev/null)" = "$puller_end0" ] \
    || { log "EVENT: the elisa puller of the 80k stop ended"; exit 0; }
  now="$step|$sline|$slog"
  [ "$now" != "$last" ] || { log "ANOMALY: no new head step and no new score line in 5 min: $step | $sline"; exit 1; }
  last=$now
done
log "heartbeat: head $d, $step; score loop: $sline; newest score.log: ${slog:-none}"
