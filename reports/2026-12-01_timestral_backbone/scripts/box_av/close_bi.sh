#!/bin/bash
# cf#513, 2026-12-23: the end of cf-513bi after the event BI HEAD STOP (go_bj2.sh). In order:
#   1. no head process on bi (follow_heads.sh, train_head.py, head_lookahead.py, head_sampler.sh), else no end;
#   2. the run folder of the GRU on bi without the .pth files to elisa (<run>/box_files_cf-513bi/);
#   3. s3_complete_check.py for the bi part of the GRU (the saves 65k to 80k, the 60k and 80k optimizer files, the _final pair);
#   4. at COMPLETE: the S3 puller of the GRU trainer for bi stops (by PID), the event BI END.
#   setsid -f nohup bash close_bi.sh >> logs/close_bi.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; PY=/home/jupyter/rnd/.venv/bin/python3
BI=root@174.78.228.101; BIP=41004; A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xi() { timeout "${T:-120}" ssh -n $O -p "$BIP" "$BI" "$@"; }
log() { echo "$(date -u +%FT%TZ) close_bi: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start"
left=$(xi "pgrep -f '[t]rain_head.py|[f]ollow_heads.sh|[h]ead_lookahead.py|[h]ead_sampler.sh|[s]core_one.sh|[t]rain.py' | paste -sd' '")
[ -z "$left" ] || { ev "BI END PROBLEM: processes left on bi: $left"; exit 2; }
log "GPU: $(xi 'nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader')"
mkdir -p "$CF/$A6/box_files_cf-513bi"
timeout 900 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='__pycache__' -e "ssh -p $BIP $O" "$BI:/workspace/cf513/$A6/" "$CF/$A6/box_files_cf-513bi/" \
  || { ev "BI END PROBLEM: no copy of the run folder"; exit 2; }
log "the run folder to elisa: $(find "$CF/$A6/box_files_cf-513bi" -type f | wc -l) files"
T=1800 timeout 1800 "$PY" "$CF/tools_sigrege01/s3_complete_check.py" "$A6" "$BI" "$BIP" --stops "65 70 75 80" --keep-optimizer "60 80" > "$L/s3_complete_${A6}_bi.txt" 2>&1
res=$(tail -n 1 "$L/s3_complete_${A6}_bi.txt" | sed "s/$A6/[row 6]/")
log "the S3 check: $res"
case $res in *": COMPLETE"*) ;; *) ev "BI END PROBLEM: the S3 check: $res"; exit 2;; esac
for p in $(pgrep -f 'pull_box_v2.sh'); do
  tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513bi$' || continue
  [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] || continue
  log "stop the trainer puller of bi: PID $p"; kill "$p"
done
ev "BI END: no process left on cf-513bi; the run folder logs on elisa (box_files_cf-513bi); the S3 check of the bi part: COMPLETE; the trainer puller stopped"
log "end"
