#!/bin/bash
# cf#513, 2026-12-23: the end of cf-513bh after the seed 3 trainer (blue seed 3) reached 80k. In order:
#   1. wait for the event RUN END IN S3 of seed 3 (end_copy_bh.sh: the 80k pair and the 2 _final files in S3);
#   2. no trainer process on bh (train.py, supervise.sh), else no end;
#   3. the logs of the run folder to elisa (<run>/logs_box/ for end_records2_av.py) and the run folder without .pth files
#      (<run>/box_files_cf-513bh/);
#   4. logs_to_s3_2_av.py cf-513bh <run> (the losses CSV, train.log, supervise.log, stop_at.log to S3);
#   5. s3_complete_check.py (the saves, the optimizer files of 10k, 20k, 40k, 60k and 80k, the _final pair);
#   6. at COMPLETE: the S3 puller of the trainer stops (by PID), the event BH END.
#   setsid -f nohup bash close_bh.sh >> logs/close_bh.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; PY=/home/jupyter/rnd/.venv/bin/python3
B=root@70.69.196.44; P=17065; C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) close_bh: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for RUN END IN S3 of seed 3"
until grep -q -E "^[^ ]+ RUN END IN S3 $C3:" "$L/events.log"; do sleep 60; done
log "$(grep -E "^[^ ]+ RUN END IN S3 $C3:" "$L/events.log" | tail -n 1 | sed "s/$C3/[C0 seed 3]/" | cut -c1-160)"
until [ "$(x "grep -c -E 'stop file, end|starts used, end' /workspace/cf513/$C3/logs/supervise.log")" -ge 1 ] 2> /dev/null; do sleep 60; done
left=$(x "pgrep -f '[t]rain.py|[s]upervise.sh|[t]rain_sampler.sh' | paste -sd' '")
[ -z "$left" ] || { ev "BH END PROBLEM: processes left on bh: $left"; exit 2; }
mkdir -p "$CF/$C3/logs_box" "$CF/$C3/box_files_cf-513bh"
timeout 900 rsync -a -e "ssh -p $P $O" "$B:/workspace/cf513/$C3/logs/" "$CF/$C3/logs_box/" || { ev "BH END PROBLEM: no copy of the logs"; exit 2; }
timeout 900 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='__pycache__' -e "ssh -p $P $O" "$B:/workspace/cf513/$C3/" "$CF/$C3/box_files_cf-513bh/" \
  || { ev "BH END PROBLEM: no copy of the run folder"; exit 2; }
log "the logs to elisa: $(ls "$CF/$C3/logs_box" | wc -l) files in logs_box, $(find "$CF/$C3/box_files_cf-513bh" -type f | wc -l) files in box_files_cf-513bh"
timeout 1200 "$PY" "$W/logs_to_s3_2_av.py" cf-513bh "$C3" > "$L/logs_to_s3_bh.log" 2>&1
log "logs_to_s3: $(tail -n 2 "$L/logs_to_s3_bh.log" | sed "s/$C3/[C0 seed 3]/g" | paste -sd' ' | cut -c1-200)"
timeout 1800 "$PY" "$CF/tools_sigrege01/s3_complete_check.py" "$C3" "$B" "$P" --stops "10 20 40 80" --keep-optimizer "10 20 40 60 80" > "$L/s3_complete_${C3}.txt" 2>&1
res=$(tail -n 1 "$L/s3_complete_${C3}.txt" | sed "s/$C3/[C0 seed 3]/")
log "the S3 check: $res"
case $res in *": COMPLETE"*) ;; *) ev "BH END PROBLEM: the S3 check: $res"; exit 2;; esac
for p in $(pgrep -f 'pull_box_v2.sh'); do
  tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513bh$' || continue
  [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] || continue
  log "stop the trainer puller of bh: PID $p"; kill "$p"
done
ev "BH END: the seed 3 trainer ended at 80k; no trainer process on cf-513bh; the logs on elisa and in S3; the S3 check: COMPLETE; the trainer puller stopped"
log "end"
