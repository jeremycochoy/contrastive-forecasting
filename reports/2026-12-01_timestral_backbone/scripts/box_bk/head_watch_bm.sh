#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 12:50 UTC): the watch of the 130k head on cf-513bm GPU 0 (heads_bm.sh), for the
# events of the brief. For each stop of STOPS (default 130): at HEAD START in logs/heads_bm.log, an event; then the head rate over the 10 min
# after the first write of the head CSV (the write times of head<k>_rows.tsv, as relay2_bl.sh) and the link use of cf-513bm (the received
# bytes of /proc/net/dev) over the same 10 min: an event HEAD RATE, and HEAD RATE ALARM under MIN_RATE (1.2 steps/s); at HEAD END (or
# HEAD FAILED), an event. The puller of cf-513bm copies the head final and its CSV to elisa.
#   STOPS="130" setsid -f nohup bash head_watch_bm.sh >> logs/head_watch_bm.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN
BM=root@199.126.134.31; PM=46920; STOPS=${STOPS:-130}; MIN_RATE=${MIN_RATE:-1.2}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xm() { timeout "${T:-120}" ssh -n $O -p "$PM" "$BM" "$@"; }
log() { echo "$(date -u +%FT%TZ) head_watch_bm: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
rx() { xm "python3 -c \"print(sum(int(l.split()[1]) for l in open('/proc/net/dev').readlines()[2:] if not l.strip().startswith('lo:')))\""; }
log "start: stops $STOPS"
for k in $STOPS; do
  until line=$(xm "grep -m 1 -E 'HEAD (START|FAILED) ${k}k' $R/logs/heads_bm.log" 2> /dev/null); [ -n "$line" ]; do sleep 60; done
  grep -q "HEAD FAILED" <<< "$line" && { ev "HEAD FAILED $RUN ${k}k on cf-513bm: $(cut -c1-200 <<< "$line")"; continue; }
  t0=$(date +%s); ev "HEAD START $RUN ${k}k on cf-513bm GPU 0: $(cut -c1-40 <<< "$line") (the Hub stream with token 2, the trainer has ended)"
  name=$(sed -nE 's#.*save .*/([^/ ]+)\.pth .*#\1#p' <<< "$line"); csv=$R/heads/checkpoints/${name}_resblock_losses.csv
  until [ "$(xm "wc -l < $csv 2> /dev/null")" -ge 2 ] 2> /dev/null; do
    xm "grep -q -E 'HEAD (END|FAILED) ${k}k' $R/logs/heads_bm.log" 2> /dev/null && break
    [ $(( $(date +%s) - t0 )) -ge 3600 ] && break
    sleep 10
  done
  t1=$(date +%s); r1=$(rx); sleep 600; r2=$(rx); t2=$(date +%s)
  mkdir -p "$L/head_bm_$k"; scp -q -P "$PM" $O "$BM:$R/logs/head${k}_rows.tsv" "$BM:$R/logs/head${k}_gpu.csv" "$L/head_bm_$k/" 2> /dev/null
  rate=$(python3 - "$L/head_bm_$k/head${k}_rows.tsv" "$L/head_bm_$k/head${k}_gpu.csv" "$t1" "$t2" "$t0" << 'PYEOF'
import datetime
import sys
rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 2]
t1, t2, t0 = map(int, sys.argv[3:])
writes = [(t, n - 1) for (t, n), (_, m) in zip(rows[1:], rows) if n != m]
inside = [w for w in writes if t1 - 15 <= w[0] <= t2]
gpu = []
for line in open(sys.argv[2]):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 4 and p[2].isdigit():
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        gpu.append((t, int(p[1]), int(p[2])))
use = [g[1] for g in gpu if t1 <= g[0] <= t2]
peak = max((g[2] for g in gpu), default=0)
first = writes[0] if writes else None
if len(inside) >= 2:
    (a, sa), (b, sb) = inside[0], inside[-1]
    print(f"{(sb - sa) / (b - a):.2f} steps/s (steps {sa} to {sb} of the CSV in {b - a} s); the first CSV write at step {first[1]}, "
          f"{first[0] - t0} s after the head start; GPU use mean {sum(use) / max(len(use), 1):.1f} %, peak GPU memory {peak} MiB")
else:
    print(f"0.00 steps/s (fewer than 2 CSV writes in the window; {len(writes)} writes in all); peak GPU memory {peak} MiB")
PYEOF
)
  link=$(python3 -c "print(f'{($r2 - $r1) / ($t2 - $t1) / 1e6:.1f}')" 2> /dev/null)
  value=${rate%% steps/s*}
  ev "HEAD RATE $RUN ${k}k on cf-513bm GPU 0: $rate; link of cf-513bm $link MB/s received; the 15k head ends in about $(python3 -c "print(f'{15000 / max($value, 0.01) / 3600:.1f}')") h"
  python3 -c "import sys; sys.exit(0 if $value < $MIN_RATE else 1)" && ev "HEAD RATE ALARM $RUN ${k}k on cf-513bm: $value steps/s, under $MIN_RATE; link of cf-513bm $link MB/s received"
  until end=$(xm "grep -m 1 -E 'HEAD (END|FAILED) ${k}k' $R/logs/heads_bm.log" 2> /dev/null); [ -n "$end" ]; do sleep 60; done
  ev "$(sed -E 's/^[^ ]+ heads \(cf-513bm GPU [0-9]+\): //' <<< "$end" | cut -c1-200) ($RUN, cf-513bm; its 3 scores on GPU 1 follow)"
done
log "end: stops $STOPS"
