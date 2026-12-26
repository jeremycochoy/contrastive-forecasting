#!/bin/bash
# cf#513, 2026-12-22 (cf-513av): the short waiter of the runner. It shows the new lines of logs/events.log after the last line that it
# showed (logs/wait_ev_seen), and ends at the first key line or after MAX s (default 580). Then one status line: the step of each
# trainer, the step of each head, the GPUs, the credit.
#   bash wait_ev_av.sh [MAX]
L=/home/jupyter/cf_runs/cf-513/runner/box_av/logs; E=$L/events.log; S=$L/wait_ev_seen; MAX=${1:-580}; t0=$(date +%s)
KEY='CHECK RESUME|RESUME START|SWITCH ABORT|HEAD SMOKE|TRAINER START|FIRST SAVE CHECK|ROW START|BN SAVE IN S3|HEAD START|HEAD END|STOP COMPLETE|RUN END IN S3|JOBS END|FAILED|FAIL |OOM|ALARM|STOP RULE|PROBLEM|ABORT|CREDIT UNDER|trainer ended|supervise.sh start|HOLD GPU|RESUME SAVE CHECK|L9 PAUSE|GRU GUARD|HUB BACK|STALL AT|COPY DONE|COPY CHECK|BG PHASE 2|GRU MOVE|SCORE QUEUE|429 GROWS|L9 GUARD|AT L9 END|HEAD PAUSE|SEED3 GUARD|AT GRU HEAD END|BJ |BI HEAD|BG HOLD|QUEUE ON FREE GPU|BI END|QUEUE HOLD END|SHA256 CHECK|BH END|BJ HOLD END|SEED3 HEADS SWAP|C3 STOP RECORD|SCORE QUEUE END|BOX END'
n0=$(cat "$S" 2> /dev/null || wc -l < "$E")
while :; do
  n=$(wc -l < "$E")
  if [ "$n" -gt "$n0" ] && tail -n +"$((n0 + 1))" "$E" | grep -q -E "$KEY"; then sleep 5; break; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && break
  sleep 20
done
n=$(wc -l < "$E"); echo "$n" > "$S"
[ "$n" -gt "$n0" ] && tail -n +"$((n0 + 1))" "$E" | sed -E 's/timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k/[F]/g; s/timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k/[F+Lrep]/g; s/timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k/[BN]/g' | cut -c1-500
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
st=$(timeout 60 ssh -n $O -p 37502 root@70.78.140.110 'for d in /workspace/cf513/timestral_*; do [ -f $d/logs/train.log ] || continue; n=$(basename $d); case $n in *d512h8*rep0*) s="[F]";; *d512h8*rep1c*) s="[F+Lrep]";; *norep*) s="[BN]";; *) s=$n;; esac; t=$(grep -E "^\[ *[0-9]+\]" $d/logs/train.log | tail -n 1 | sed -E "s/^\[ *([0-9]+)\].* ([0-9.]+) steps\/s.*/\1 at \2/"); h=""; for f in $d/logs/head_*k.log; do [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 900 ] && h="$h head $(basename $f .log | cut -c6-) $(grep -E "^\[ *[0-9]+\]" $f | tail -n 1 | sed -E "s/^\[ *([0-9]+)\].* ([0-9.]+) steps\/s.*/\1 at \2/")"; done; printf "%s %s%s; " "$s" "$t" "$h"; done; echo "GPUs $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | paste -sd" " | tr "," "/")"' 2> /dev/null)
echo "$(date -u +%T) $st credit $(tail -n 1 "$L/credit.log" | cut -d' ' -f2)"
