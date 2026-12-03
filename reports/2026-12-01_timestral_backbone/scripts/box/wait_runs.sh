#!/bin/bash
# The wait of the runner of cf#513, round 3 (one foreground step of at most 5 minutes). It waits at most
# $1 s (default 280) for a condition on elisa ($2, a shell test), or for an error on the box of a run of
# RUNS (a Traceback in a log, an EMERGENCY save, a NaN in train.log). Then it prints the status line of
# each run that has a box in $CF/boxes.tsv.
#   bash wait_runs.sh [<max s>] ['<test>']
max=${1:-280}; cond=${2:-false}
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
H="${BOX_H:-/workspace/cf513}"
RUNS="${RUNS:-timestral_dhf8_align timestral_dhf8_tau03}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
target_of() { awk -F'\t' -v r="$1" '$1 !~ /^#/ && $3 == r {t = $2} END {print t}' "$CF/boxes.tsv" 2> /dev/null; }
box_err() {
  local r t
  for r in $RUNS; do
    t=$(target_of "$r"); [ -n "$t" ] || continue
    timeout 40 ssh -n $O $t "cd $H/$r 2> /dev/null || exit 0
      n=\$(cat logs/*.log 2> /dev/null | grep -c Traceback); [ \"\$n\" -gt 0 ] && echo '$r: '\$n' Traceback'
      ls checkpoints/*EMERGENCY* > /dev/null 2>&1 && echo '$r: EMERGENCY save'
      grep -q -i -E '\bnan\b' logs/train.log 2> /dev/null && echo '$r: NaN in train.log'; true"
  done
}
end=$(( $(date +%s) + max ))
while [ "$(date +%s)" -lt "$end" ]; do
  bash -c "$cond" && { echo "condition met: $cond"; break; }
  e=$(box_err); [ -n "$e" ] && { echo "BOX ERROR: $e"; break; }
  sleep 30
done
for r in $RUNS; do [ -n "$(target_of "$r")" ] && bash "$HERE/status.sh" "$r" | cut -c1-260; done
true
