#!/bin/bash
# cf#513, 2026-12-16: the SWAP of the orchestrator (the order of the user of about 22:15 UTC: "If the 8+8 turn out bad and it's
# not decode, you can stop it and redo 8+8 with patch 16."). In order:
#   1. run 3 (patch 32) stops at once: the file stop in its run folder (supervise.sh then starts no trainer), stop_at.sh
#      ends, SIGTERM to the PID of trainer.pid (SIGKILL after 60 s). Its saves and records stay; its elisa puller goes on.
#   2. GPU 2 is free (no process, less than 1,000 MiB in use), else ABORT.
#   3. start_w32k.sh of the patch-16 run on GPU 2 (the checks, the puller, the first steps, the 1k check).
#   bash swap_p16.sh >> logs/swap_p16.log 2>&1
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_ramp; L=$W/logs; H=/workspace/cf513
OLD=timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k; NEW=timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k
B=root@76.71.90.228; P=41463
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) swap_p16: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
R=$H/$OLD
pid=$(x "cat $R/trainer.pid")
log "run 3 ($OLD): trainer PID $pid, the last line: $(x "grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1" | cut -c1-80)"
x "touch $R/stop; for q in \$(pgrep -f '^bash stop_at[.]sh'); do [ \"\$(readlink /proc/\$q/cwd)\" = $R ] && kill \$q; done; kill -TERM $pid" || { log "ABORT: no stop of run 3"; exit 2; }
for i in $(seq 1 12); do x "kill -0 $pid 2> /dev/null" || break; sleep 5; done
x "kill -0 $pid 2> /dev/null" && { log "the trainer runs after 60 s: SIGKILL"; x "kill -KILL $pid"; sleep 5; }
x "kill -0 $pid 2> /dev/null" && { log "ABORT: the trainer $pid still runs"; exit 2; }
last=$(x "ls $R/checkpoints/ | grep -E '_[0-9]+k_optimizer[.]pth\$' | sed -E 's/.*_([0-9]+)k_optimizer[.]pth/\1/' | sort -n | tail -n 1")
ev "SWAP: run 3 ($OLD) stopped at once by the runner (PID $pid; the newest save pair on the box: ${last}k); its saves and records stay"
for i in $(seq 1 12); do
  used=$(x "nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
  [ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] && break; sleep 5
done
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || { log "ABORT: GPU 2 is not free: $used"; exit 2; }
log "GPU 2 is free ($used); start_w32k.sh $NEW 2"
bash "$W/start_w32k.sh" "$NEW" 2 >> "$L/start_$NEW.log" 2>&1
log "start_w32k.sh: $(tail -n 1 "$L/start_$NEW.log" | cut -c1-200)"
