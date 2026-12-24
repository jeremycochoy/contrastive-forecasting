#!/bin/bash
# cf#513, 2026-12-21 (runner 2): the order of the orchestrator (about 13:05 UTC, the user: "You can move the [C]+LRep on the
# box once the box is ready."): stop the elisa trainer right after its 25k save, when both files of the 25k pair are whole;
# first supervise.sh and stop_at.sh (so that nothing starts the trainer again), then the trainer, by PID only. The box
# runner resumes the run from 25k on cf-513ar. In order:
#   1. wait for <run>_25k_optimizer.pth, 20 s after its last write; then torch.load of the 2 files on the CPU (else again
#      after 15 s);
#   2. SIGTERM to supervise.sh and to stop_at.sh (and its sleep), each after a check of its command and its cwd;
#   3. the file stop of the run folder (oom_guard.sh then ends; no new start);
#   4. SIGTERM to the trainer of trainer.pid after a check of its command and its cwd, SIGKILL after 60 s; then run.sh ends;
#   5. the md5 of the 2 files of the 25k pair, the last step of the losses CSV, GPU 0.
#   setsid -f nohup bash stop_after_25k.sh >> logs/stop_after_25k.log 2>&1 < /dev/null
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
RUN=$(basename "$D"); B=$D/checkpoints/${RUN}_25k.pth; O=$D/checkpoints/${RUN}_25k_optimizer.pth
SUP=2052188; STOPAT=2052190
log() { echo "$(date -u +%FT%TZ) stop_after_25k: $*"; }
is() {  # PID $1 runs a command that contains $2, from the run folder
  [ -e "/proc/$1" ] && tr '\0' ' ' < "/proc/$1/cmdline" | grep -q -- "$2" && [ "$(readlink "/proc/$1/cwd")" = "$D" ]
}
log "wait for the whole 25k pair: $(basename "$B") and $(basename "$O")"
while true; do
  if [ -s "$O" ] && [ $(( $(date +%s) - $(stat -c %Y "$O") )) -ge 20 ]; then
    if OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'])" "$B" "$O" > "$D/logs/stop_after_25k_check.txt" 2>&1; then
      break
    fi
    log "the 25k pair does not load yet: $(tail -n 1 "$D/logs/stop_after_25k_check.txt" | cut -c1-120)"
  fi
  sleep 15
done
log "the 25k pair loads ($(cat "$D/logs/stop_after_25k_check.txt"))"
if is "$SUP" "supervise.sh"; then kill -TERM "$SUP"; log "SIGTERM to supervise.sh $SUP"; else log "supervise.sh $SUP: not found"; fi
if is "$STOPAT" "stop_at.sh"; then
  kids=$(pgrep -P "$STOPAT"); kill -TERM "$STOPAT"; log "SIGTERM to stop_at.sh $STOPAT"
  for k in $kids; do tr '\0' ' ' < "/proc/$k/cmdline" 2> /dev/null | grep -q "^sleep" && kill -TERM "$k"; done
else log "stop_at.sh $STOPAT: not found"; fi
sleep 2
for p in "$SUP" "$STOPAT"; do kill -0 "$p" 2> /dev/null && log "WARNING: $p still runs"; done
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
