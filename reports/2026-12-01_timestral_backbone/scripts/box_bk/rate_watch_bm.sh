#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 14:00 UTC: "if it stays under 1.8 steps/s for 30 min, tell me with the data wait,
# the Hub gate of the box and the count of failed reads"): the rate of the trainer of cf-513bm. Each 2 min: the rows of the losses CSV of the
# resume (logs/rate_bm.tsv: "<unix time> <rows>"), and the rate over the last 10 min. When this rate stays under MIN (1.8 steps/s) for 30
# min: the data wait (100 % minus the mean GPU 0 use over 120 s), the Hub gate of the box with token 2 (hub_rate_t2.sh), the failed range
# reads and the replaced chunks of train.log; one event TRAINER SLOW, once for each slow time (the rate at MIN or more ends it). It ends at
# the end of the trainer (supervise.sh) or at the file STOP_WATCH.
#   setsid -f nohup bash rate_watch_bm.sh >> logs/rate_watch_bm.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN
BM=root@199.126.134.31; PM=46920; MIN=${MIN:-1.8}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xm() { timeout "${T:-90}" ssh -n $O -p "$PM" "$BM" "$@"; }
log() { echo "$(date -u +%FT%TZ) rate_watch_bm: $*"; }
slow=""; told=""
log "start (MIN $MIN steps/s)"
while [ ! -e "$W/STOP_WATCH" ]; do
  n=$(xm "wc -l < \$(ls -t $R/checkpoints/${RUN}_r[0-9]*_losses.csv | head -n 1)")
  now=$(date +%s)
  [ -n "$n" ] && echo "$now $n" >> "$L/rate_bm.tsv"
  rate=$(python3 - "$L/rate_bm.tsv" << 'PY'
import sys
rows = [tuple(map(int, l.split())) for l in open(sys.argv[1]) if len(l.split()) == 2]
t1, n1 = rows[-1]
old = [r for r in rows if t1 - r[0] >= 600]
if old:
    t0, n0 = old[-1]
    print(f"{(n1 - n0) / (t1 - t0):.2f}")
PY
)
  if [ -n "$rate" ]; then
    if python3 -c "import sys; sys.exit(0 if $rate < $MIN else 1)"; then
      [ -n "$slow" ] || slow=$now
      if [ -z "$told" ] && [ $(( now - slow )) -ge 1800 ]; then
        smi=$(T=200 xm "timeout 120 nvidia-smi -i 0 --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1 | awk '{s+=\$1; n++} END {printf \"%.1f\", s/n}'")
        gate=$(BOX=$BM BOX_PORT=$PM INDEX=$CF/code_756450d0/gift_pretrain_index.json.gz MIN=100 timeout 700 bash "$W/hub_rate_t2.sh" 2>&1 | grep -o -E 'network interfaces [0-9.]+ MB/s|\((token|anonymous)\)' | paste -sd' ')
        fr=$(xm "grep -c 'failed, try' $R/logs/train.log; grep -c 'a chunk failed' $R/logs/train.log; grep -c '429' $R/logs/train.log" | paste -sd' ')
        read -r f1 f2 f3 <<< "$fr"
        step=$(xm "grep -E '^\[ *[0-9]+\]' $R/logs/train.log | tail -n 1 | cut -c1-60")
        echo "$(date -u +%FT%TZ) TRAINER SLOW $RUN on cf-513bm: under $MIN steps/s for 30 min (the rate over the last 10 min: $rate steps/s; the last log line: $step); data wait about $(python3 -c "print(f'{100 - ${smi:-0}:.0f}')") % (GPU 0 use mean ${smi:-?} % over 120 s); the Hub gate of the box with token 2: ${gate:-no answer}; train.log since the resume: ${f1:-?} failed range reads, ${f2:-?} replaced chunks, ${f3:-?} lines with 429" >> "$L/events.log"
        told=yes; log "TRAINER SLOW told"
      fi
    else
      [ -n "$slow" ] && log "the rate is $rate steps/s again: the slow time ends"
      slow=""; told=""
    fi
  fi
  log "rate over 10 min: ${rate:-?} steps/s; slow since: ${slow:-none}"
  xm "grep -q -E 'stop file, end|EMERGENCY save|starts used, end' $R/logs/supervise.log" 2> /dev/null && { log "the trainer ended: end"; exit 0; }
  sleep 120
done
log "STOP_WATCH: end"
