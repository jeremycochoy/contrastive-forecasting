#!/bin/bash
# cf#513, 2026-12-22 (22:2x UTC): heartbeat3_ba.sh = heartbeat2_ba.sh with only the keys that need an action of the runner (no HEAD START, HEAD END, HEAD IN S3, RUN END). The text of heartbeat2_ax.sh of box_ax (runner [17c306]) for cf-513ba: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): v2 (15:3x UTC: also LOSS UP and NOTE, the stop rule of the orchestrator) of heartbeat_aw.sh of box_aw for cf-513ba (the waiter of this runner). It ends at the first
# new key line of logs/events.log after line N, or after MAX s. It prints the new lines (the run names as their rows), the last log
# line of each trainer on the box, the GPUs, the claims of the queue and the last credit line.
#   bash heartbeat_ba.sh <N> [MAX]
N=${1:?}; MAX=${2:-3000}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs; E=$L/events.log; t0=$(date +%s)
KEY='STOP COMPLETE|NO JOB|DRAIN|HOLD|FAILED|FAIL |OOM|ALARM|STOP RULE|PROBLEM|ABORT|CREDIT UNDER|LOSS UP|NOTE \(no stop|supervise.sh start'
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
B=root@76.71.90.228; P=33045
short() { sed -E 's/timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k(_ab[0-9]+_[a-z0-9_]+)?/[EL\1]/g; s/timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k(_abC[0-9]_[a-z0-9_]+)?/[BS\1]/g'; }
why="HEARTBEAT"; touch "$E"
while :; do
  n=$(wc -l < "$E")
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -qE "$KEY"; then why="EVENT"; sleep 5; break; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && break
  sleep 15
done
n=$(wc -l < "$E")
echo "$why $(date -u +%FT%TZ); LINES $n"
[ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | short | cut -c1-700
timeout 60 ssh -n $O -p $P $B 'for f in /workspace/cf513/timestral_*/logs/train.log; do [ -f $f ] && echo "$(basename $(dirname $(dirname $f))): $(grep -E "^\[ *[0-9]+\]" $f | tail -n 1 | cut -c1-100)"; done; for f in /workspace/cf513/timestral_*/logs/head_*k.log; do [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 900 ] && echo "$(basename $(dirname $(dirname $f))) $(basename $f): $(tail -n 1 $f | cut -c1-100)"; done; echo "GPUs: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd";")"; tail -n 1 /workspace/logs/copy_gift.log' 2> /dev/null | short
echo "claims: $(ls "$CF/ablation_claims" | wc -l) ($(for d in "$CF"/ablation_claims/*/; do [ -f "$d/owner.txt" ] && cut -d' ' -f1 "$d/owner.txt"; done | sort | uniq -c | paste -sd' '))"
echo "credit: $(tail -n 1 "$L/credit.log")"
