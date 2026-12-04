#!/bin/bash
# Round 5 of cf#513 (the switch to the fast code): a copy of supervise.sh that reads run_fast.env and starts
# run_fast.sh. It never starts a run from zero: with no whole save, it ends with exit code 1.
# Keeps the trainer of this folder alive (cf#513, after supervise_<run>.sh of #489). When the trainer
# ends before the stop, it starts run_fast.sh again with --resume <the newest whole save> (a backbone and
# its optimizer file that both load). It ends at the file stop (stop_at.sh writes it after the save of
# STOP_K), at an EMERGENCY save (a NaN loss: no new start), or after MAX_STARTS starts.
#   cd <run folder> && setsid -f nohup bash supervise_fast.sh >> logs/supervise_fast.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run_fast.env"
MAX_STARTS="${MAX_STARTS:-20}"
log() { echo "$(date -u +%FT%TZ) supervise: $*"; }
newest_save() {  # the newest numbered save of the run whose 2 files load, or nothing
  python3 - "$R/checkpoints" "$RUN" <<'PY'
import os, re, sys
import torch
folder, run = sys.argv[1], sys.argv[2]
names = set(os.listdir(folder)) if os.path.isdir(folder) else set()
found = []
for n in names:
    m = re.fullmatch(re.escape(run) + r"(?:_r(\d+))?_(\d+)k\.pth", n)
    if m and n[:-4] + "_optimizer.pth" in names:
        found.append((int(m.group(2)), int(m.group(1) or 1), n))
for _, _, n in sorted(found, reverse=True):
    try:
        torch.load(os.path.join(folder, n), map_location="cpu")
        state = torch.load(os.path.join(folder, n[:-4] + "_optimizer.pth"), map_location="cpu",
                           weights_only=False)
        print(os.path.join(folder, n), state["step"])
        break
    except Exception as e:
        print(f"{n}: does not load ({str(e)[:100]})", file=sys.stderr)
PY
}
mkdir -p "$R/logs"
for start in $(seq 1 "$MAX_STARTS"); do
  [ -e "$R/stop" ] && { log "stop file, end"; exit 0; }
  if ls "$R"/checkpoints/*EMERGENCY* > /dev/null 2>&1; then log "an EMERGENCY save (NaN): no new start, end"; exit 1; fi
  save=""; step=""
  read -r save step < <(newest_save) || true
  if [ -z "${save:-}" ]; then
    log "start $start of $MAX_STARTS: no whole save: end (no run from zero)"; exit 1
  elif [ -n "${save:-}" ]; then
    log "start $start of $MAX_STARTS: resume from $save (step $step)"
    bash "$R/run_fast.sh" "$save" >> "$R/logs/train.log" 2>&1
  fi
  rc=$?
  log "the trainer ended with code $rc"
  [ -e "$R/stop" ] && { log "stop file, end"; exit 0; }
  sleep 60
done
log "$MAX_STARTS starts used, end"; exit 1
