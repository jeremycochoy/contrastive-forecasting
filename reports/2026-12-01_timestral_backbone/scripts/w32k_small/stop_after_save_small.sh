#!/bin/bash
# cf#513, 2026-12-21 (runner 2): stop_after_25k.sh of w32k_c_rep1c for a small run (TAG S64 or S128). The order of the
# orchestrator (about 13:58 UTC): stop S64 right after its next whole save and keep its saves; the no-sphere S64 gets no
# heads, and GPU 0 waits for the sphere commit. In order:
#   1. wait for <run>_<k>k_optimizer.pth, 20 s after its last write; then torch.load of the 2 files of the pair on the CPU
#      (else again after 15 s);
#   2. SIGTERM to supervise.sh, stop_at.sh (and its sleep) and elisa_jobs.sh of the run folder (found by their cwd);
#   3. the file stop of the run folder (oom_guard_small.sh then ends; no new start);
#   4. SIGTERM to the trainer of trainer.pid after a check of its command and its cwd, SIGKILL after 60 s;
#   5. the md5 of the 2 files of the pair, the last step of the losses CSV, GPU 0.
#   setsid -f nohup bash stop_after_save_small.sh <TAG> <k> >> logs/stop_after_save_<TAG>.log 2>&1 < /dev/null
TAG=$1; K=$2; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
B=$D/checkpoints/${RUN}_${K}k.pth; O=$D/checkpoints/${RUN}_${K}k_optimizer.pth
log() { echo "$(date -u +%FT%TZ) stop_after_save ($TAG): $*"; }
is() {  # PID $1 runs a command that contains $2, from the run folder
  [ -e "/proc/$1" ] && tr '\0' ' ' < "/proc/$1/cmdline" | grep -q -- "$2" && [ "$(readlink "/proc/$1/cwd")" = "$D" ]
}
of() { local p; for p in $(pgrep -f "bash $1"); do is "$p" "$1" && echo "$p"; done; }
log "wait for the whole ${K}k pair: $(basename "$B") and $(basename "$O")"
while true; do
  if [ -s "$O" ] && [ $(( $(date +%s) - $(stat -c %Y "$O") )) -ge 20 ]; then
    if OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$B" "$O" > "$D/logs/stop_after_save_check.txt" 2>&1; then
      break
    fi
    log "the ${K}k pair does not load yet: $(tail -n 1 "$D/logs/stop_after_save_check.txt" | cut -c1-120)"
  fi
  sleep 15
done
log "the ${K}k pair loads ($(cat "$D/logs/stop_after_save_check.txt"))"
for name in supervise.sh stop_at.sh elisa_jobs.sh; do
  for p in $(of "$name"); do
    kids=$(pgrep -P "$p"); kill -TERM "$p"; log "SIGTERM to $name $p"
    for k in $kids; do tr '\0' ' ' < "/proc/$k/cmdline" 2> /dev/null | grep -q "^sleep" && kill -TERM "$k"; done
  done
done
sleep 2
for name in supervise.sh stop_at.sh elisa_jobs.sh; do [ -n "$(of "$name")" ] && log "WARNING: $name still runs"; done
touch "$D/stop"; log "the file stop written"
T=$(cat "$D/trainer.pid")
if is "$T" "train_lookahead.py"; then
  step=$(tail -n 1 "$D/checkpoints/${RUN}_losses.csv" | cut -d, -f1)
  kill -TERM "$T"; log "SIGTERM to the trainer $T (last step of the losses CSV: $step)"
  for _ in $(seq 60); do kill -0 "$T" 2> /dev/null || break; sleep 1; done
  if kill -0 "$T" 2> /dev/null; then kill -KILL "$T"; log "the trainer runs after 60 s: SIGKILL"; fi
else log "trainer $T: not the trainer of this folder, no kill"; fi
sleep 5
for p in $(pgrep -f "bash $D/run.sh"); do log "run.sh $p still runs: SIGTERM"; kill -TERM "$p"; done
log "the trainer: $(kill -0 "$T" 2> /dev/null && echo RUNS || echo ended); the last step of the losses CSV: $(tail -n 1 "$D/checkpoints/${RUN}_losses.csv" | cut -d, -f1)"
log "md5: $(md5sum "$B" | cut -c1-32) $(basename "$B"); $(md5sum "$O" | cut -c1-32) $(basename "$O")"
log "GPU 0: $(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader); processes: $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)"
log "end"
