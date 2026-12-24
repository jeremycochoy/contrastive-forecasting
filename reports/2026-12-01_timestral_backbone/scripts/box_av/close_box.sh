#!/bin/bash
# cf#513, 2026-12-24: the end of a score box (cf-513be, cf-513bg or cf-513bj) after its queue runner. In order:
#   1. wait for the event SCORE QUEUE END cf-513<x> (score_queue_av.sh: no item left);
#   2. wait (up to 40 min) for the end of the pullers of the box on elisa (pull_head_v4.sh with LABEL=cf-513<x>: the scores to elisa);
#   3. no job process on the box (score_one.sh, follow_heads.sh, train_head.py, head_sampler.sh, score.py), else no end;
#   4. each run folder of the box without .pth files to elisa (<run>/box_files_cf-513<x>/);
#   5. the event BOX END cf-513<x>.
#   setsid -f nohup bash close_box.sh <be|bg|bj> >> logs/close_<x>.log 2>&1 < /dev/null
set -uo pipefail
X=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; LABEL=cf-513$X
case $X in be) B=root@204.244.133.155; P=33917;; bg) B=root@72.19.63.172; P=50255;; bj) B=root@76.100.228.184; P=23352;; *) echo "be, bg or bj"; exit 2;; esac
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) close_box $X: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start: wait for SCORE QUEUE END $LABEL"
until grep -q -E "^[^ ]+ SCORE QUEUE END $LABEL:" "$L/events.log"; do sleep 60; done
pullers() { for p in $(pgrep -f 'pull_head_v4.sh'); do tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q "^LABEL=$LABEL\$" && echo "$p"; done | paste -sd' '; }
end=$(( $(date +%s) + 2400 ))
while [ -n "$(pullers)" ] && [ "$(date +%s)" -lt "$end" ]; do sleep 60; done
[ -z "$(pullers)" ] || { ev "BOX END PROBLEM $LABEL: pullers still run after 40 min: $(pullers)"; exit 2; }
left=$(x "pgrep -f '[s]core_one.sh|[f]ollow_heads.sh|[t]rain_head.py|[h]ead_sampler.sh|[s]core.py' | paste -sd' '")
[ -z "$left" ] || { ev "BOX END PROBLEM $LABEL: job processes left on the box: $left"; exit 2; }
n=0
for d in $(x "cd /workspace/cf513 && ls -d timestral_* 2> /dev/null"); do
  mkdir -p "$CF/$d/box_files_$LABEL"
  timeout 900 rsync -a --exclude='*.pth' --exclude='*.pt' --exclude='__pycache__' -e "ssh -p $P $O" "$B:/workspace/cf513/$d/" "$CF/$d/box_files_$LABEL/" \
    || { ev "BOX END PROBLEM $LABEL: no copy of the run folder $d"; exit 2; }
  n=$((n + 1))
done
gpu=$(x "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader" | paste -sd';')
ev "BOX END $LABEL: the queue ended, its pullers ended, no job process on the box (GPU $gpu), $n run folders without .pth files on elisa (box_files_$LABEL)"
log "end"
