#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): the waiter of this runner. It ends at the first new key line of logs/events.log
# after line N (wait_key_event.sh keys), or after MAX s. Then it prints the new lines, the last log line of each trainer, the newest
# save in S3 of each run, and the last credit line.
#   bash heartbeat_as.sh <N> [MAX]
N=${1:?}; MAX=${2:-570}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; L=$W/logs; E=$L/events.log; t0=$(date +%s)
KEY='TRAINER START|FIRST SAVE CHECK|HEAD START|HEAD END|STOP COMPLETE|RUN END IN S3|trainer ended|JOBS END|FAILED|FAIL |OOM|ALARM|STOP RULE|PROBLEM|ABORT|CREDIT UNDER|supervise.sh start|HEAD IN S3'
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
R0=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; R1=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
why="HEARTBEAT"
while :; do
  n=$(wc -l < "$E")
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -qE "$KEY"; then why="EVENT"; sleep 5; break; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && break
  sleep 15
done
n=$(wc -l < "$E")
echo "$why $(date -u +%FT%TZ); LINES $n"
[ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | sed "s/$R0/[E]/g; s/$R1/[E+Lrep]/g" | cut -c1-600
for r in $R0 $R1; do
  t=$(timeout 60 ssh -n $O -p 40696 root@71.185.123.229 "grep -E '^\[ *[0-9]+\]' /workspace/cf513/$r/logs/train.log | tail -n 1" 2> /dev/null)
  s=$(grep -oE "ckpt/${r}(_r[0-9]+)?_[0-9]+k(_optimizer)?\.pth$" "$CF/$r/s3_box_record.tsv" 2> /dev/null | tail -n 1)
  echo "$( [ $r = $R0 ] && echo '[E]' || echo '[E+Lrep]'): ${t:-no log line}; S3 newest: ${s##*/}"
done | sed "s/$R0/[E]/g; s/$R1/[E+Lrep]/g"
echo "credit: $(tail -n 1 "$L/credit.log")"
