#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md): heartbeat_av.sh of box_av for cf-513aw ([SC64], [SC128b]). The waiter of this runner. It ends at the first new
# key line of logs/events.log after line N, or after MAX s. Then it prints the new lines, the last log line of each trainer, the newest
# save in S3 of each run, the last line of each active head and score log, the GPUs, and the last credit line.
#   bash heartbeat_aw.sh <N> [MAX]
N=${1:?}; MAX=${2:-570}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_aw; L=$W/logs; E=$L/events.log; t0=$(date +%s)
KEY='GPU TESTS|TRAINER START|FIRST SAVE CHECK|FIRST BATCH DIFFERS|SAVE SCALE|HEAD START|HEAD END|STOP COMPLETE|RUN END IN S3|trainer ended|JOBS END|FAILED|FAIL |OOM|ALARM|STOP RULE|PROBLEM|ABORT|CREDIT UNDER|supervise.sh start|HEAD IN S3'
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
B=root@192.165.134.28; P=25717
R0=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; R1=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
why="HEARTBEAT"
touch "$E"
while :; do
  n=$(wc -l < "$E")
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -qE "$KEY"; then why="EVENT"; sleep 5; break; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && break
  sleep 15
done
n=$(wc -l < "$E")
echo "$why $(date -u +%FT%TZ); LINES $n"
[ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | sed "s/$R0/[SC64]/g; s/$R1/[SC128b]/g" | cut -c1-600
timeout 60 ssh -n $O -p $P $B 'for r in '"$R0 $R1"'; do [ -f /workspace/cf513/$r/logs/train.log ] && echo "$r train: $(grep -E "^\[ *[0-9]+\]" /workspace/cf513/$r/logs/train.log | tail -n 1 | cut -c1-110)"; done; for f in /workspace/cf513/timestral_*/logs/head_*k.log; do [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 900 ] && echo "$(basename $(dirname $(dirname $f))) $(basename $f): $(tail -n 1 $f | cut -c1-100)"; done; for f in /workspace/cf513/timestral_*/eval/*k/*/score.log; do [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 900 ] && echo "$(echo $f | cut -d/ -f4,6,7): $(tail -n 1 $f | tr "\r" "\n" | tail -n 1 | cut -c1-90)"; done; echo "GPUs: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd";")"' 2> /dev/null | sed "s/$R0/[SC64]/g; s/$R1/[SC128b]/g"
for r in $R0 $R1; do
  s=$(grep -oE "ckpt/${r}(_r[0-9]+)?_[0-9]+k(_optimizer)?\.pth$" "$CF/$r/s3_box_record.tsv" 2> /dev/null | tail -n 1)
  [ -n "$s" ] && echo "$( [ $r = $R0 ] && echo '[SC64]' || echo '[SC128b]') S3 newest: ${s##*/}"
done | sed "s/$R0/[SC64]/g; s/$R1/[SC128b]/g"
echo "credit: $(tail -n 1 "$L/credit.log")"
