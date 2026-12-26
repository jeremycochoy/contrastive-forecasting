#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC): the relay of the heads of [L9-Fixed] between S3, the head box cf-513bl,
# elisa and cf-513bk. For each stop of STOPS (default 10 20 40), in order:
#   1. the backbone <run>_<k>k.pth from S3 to checkpoints/ of the run folder of cf-513bl (s3_box_copy.get_to_box: curl on the box with a
#      presigned URL, a .part file, the ETag of S3 checked on the box), after the S3 record of the puller of cf-513bk names it;
#   2. at HEAD START in logs/heads_bl.log: an event; then the head rate over the 10 min after the first write of the head CSV (the write
#      times of head<k>_rows.tsv, as head_rate.py) and the link use of cf-513bl (the received bytes of /proc/net/dev) over the same 10 min.
#      An event HEAD RATE; under MIN_RATE (1.2 steps/s), also HEAD RATE ALARM (the orchestrator: "tell me at once");
#   3. at heads/<k>k.done of cf-513bl: the head final and its losses CSV to elisa ($CF/<run>/heads/checkpoints/) and the head logs to
#      $CF/<run>/logs_box_cf-513bl/; the final to heads/checkpoints/ of cf-513bk; md5 of the final on the 3 machines; then heads/<k>k.done
#      on cf-513bk (the save and the head final of cf-513bk): its scores start (scores_gpu1_bk.sh). An event HEAD END;
#   4. the backbone and the numbered head saves leave cf-513bl (a disk of 19 GB); the head final stays.
#   STOPS="10 20 40" setsid -f nohup bash relay_bl.sh >> logs/relay_bl.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN; R=$H/$RUN
BL=root@131.226.219.15; PL=40087; BK=root@122.117.118.68; PK=39007; STOPS=${STOPS:-10 20 40}; MIN_RATE=${MIN_RATE:-1.2}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xl() { timeout "${T:-120}" ssh -n $O -p "$PL" "$BL" "$@"; }
xk() { timeout "${T:-120}" ssh -n $O -p "$PK" "$BK" "$@"; }
log() { echo "$(date -u +%FT%TZ) relay_bl: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
rx() { xl "python3 -c \"print(sum(int(l.split()[1]) for l in open('/proc/net/dev').readlines()[2:] if not l.strip().startswith('lo:')))\""; }
mkdir -p "$E/heads/checkpoints" "$E/logs_box_cf-513bl"
log "start: stops $STOPS"
for k in $STOPS; do
  name=${RUN}_${k}k; key=manual/cf_runs/cf-513/$RUN/ckpt/$name.pth
  # 1. the backbone from S3
  until grep -q -F "$key" "$E/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
  for t in 1 2 3; do
    T=1200 timeout 1300 "$PY" - "$BL" "$PL" "$key" "$R/checkpoints/$name.pth" << 'PYEOF' && break
import sys
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3
import s3_box_copy as S
target, port, key, path = sys.argv[1:]
client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
box = S.Box(target, port)
held = S.head(client, key)
if held is None:
    raise SystemExit(f"{key}: not in S3")
box.run(f"mkdir -p {path.rsplit('/', 1)[0]}")
S.get_to_box(box, client, key, path, held)
print(f"{key}: on the box at {path}, size {held[0]}, ETag {held[1]} = S3")
PYEOF
    log "${k}k: the S3 copy to cf-513bl failed (try $t)"; sleep 60
  done
  xl "ls -la $R/checkpoints/$name.pth" > /dev/null || { ev "HEAD RELAY FAIL $RUN ${k}k: no backbone on cf-513bl"; continue; }
  log "${k}k: the backbone is on cf-513bl"
  # 2. the head start and its rate
  until xl "grep -q 'HEAD START ${k}k' $R/logs/heads_bl.log" 2> /dev/null; do
    xl "grep -q -E 'HEAD HOLD' $R/logs/heads_bl.log" 2> /dev/null && { ev "HEAD HOLD $RUN on cf-513bl: $(xl "grep -m 1 'HEAD HOLD' $R/logs/heads_bl.log" | cut -c1-200)"; exit 2; }
    sleep 30
  done
  t0=$(date +%s); ev "HEAD START $RUN ${k}k on cf-513bl GPU 0: $(xl "grep 'HEAD START ${k}k' $R/logs/heads_bl.log | tail -n 1" | cut -c1-60) (the Hub stream with token 1)"
  csv=$R/heads/checkpoints/${name}_resblock_losses.csv
  until [ "$(xl "wc -l < $csv 2> /dev/null")" -ge 2 ] 2> /dev/null; do
    xl "grep -q -E 'HEAD (END|FAILED) ${k}k' $R/logs/heads_bl.log" 2> /dev/null && break
    [ $(( $(date +%s) - t0 )) -ge 3600 ] && break
    sleep 10
  done
  t1=$(date +%s); r1=$(rx); sleep 600; r2=$(rx); t2=$(date +%s)
  mkdir -p "$L/head_bl_$k"; scp -q -P "$PL" $O "$BL:$R/logs/head${k}_rows.tsv" "$BL:$R/logs/head${k}_gpu.csv" "$L/head_bl_$k/" 2> /dev/null
  rate=$(python3 - "$L/head_bl_$k/head${k}_rows.tsv" "$L/head_bl_$k/head${k}_gpu.csv" "$t1" "$t2" "$t0" << 'PYEOF'
import datetime
import sys
rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 2]
t1, t2, t0 = map(int, sys.argv[3:])
writes = [(t, n - 1) for (t, n), (_, m) in zip(rows[1:], rows) if n != m]   # the write times of the CSV: (time, steps)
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
  ev "HEAD RATE $RUN ${k}k on cf-513bl: $rate; link of cf-513bl $link MB/s received; the 15k head ends in about $(python3 -c "print(f'{15000 / max($value, 0.01) / 3600:.1f}')") h"
  python3 -c "import sys; sys.exit(0 if $value < $MIN_RATE else 1)" && ev "HEAD RATE ALARM $RUN ${k}k on cf-513bl: $value steps/s, under $MIN_RATE; link of cf-513bl $link MB/s received"
  # 3. the head final to elisa and to cf-513bk
  until xl "[ -s $R/heads/${k}k.done ]" 2> /dev/null; do
    xl "grep -q 'HEAD FAILED ${k}k' $R/logs/heads_bl.log" 2> /dev/null && { ev "HEAD FAILED $RUN ${k}k on cf-513bl: $(xl "tail -n 3 $R/logs/head_${k}k.log" | paste -sd'|' | cut -c1-300)"; continue 2; }
    sleep 60
  done
  hb=$(xl "sed -n 's/^head //p' $R/heads/${k}k.done"); hn=$(basename "$hb")
  XS="ssh -p $PL $O"
  timeout 900 rsync -a -e "$XS" "$BL:$hb" "$BL:$R/heads/checkpoints/${name}_resblock_losses.csv" "$E/heads/checkpoints/" < /dev/null
  timeout 600 rsync -a --include="head_${k}k.log" --include="head${k}_*" --include='heads_bl.log' --include='head_sampler.log' --exclude='*' -e "$XS" "$BL:$R/logs/" "$E/logs_box_cf-513bl/" < /dev/null
  m_bl=$(xl "md5sum < $hb | cut -c1-32"); m_el=$(md5sum < "$E/heads/checkpoints/$hn" | cut -c1-32)
  [ -n "$m_bl" ] && [ "$m_bl" = "$m_el" ] || { ev "HEAD RELAY FAIL $RUN ${k}k: md5 of the final cf-513bl $m_bl elisa $m_el"; continue; }
  xk "mkdir -p $R/heads/checkpoints" && timeout 900 scp -q -P "$PK" $O "$E/heads/checkpoints/$hn" "$E/heads/checkpoints/${name}_resblock_losses.csv" "$BK:$R/heads/checkpoints/"
  m_bk=$(xk "md5sum < $R/heads/checkpoints/$hn | cut -c1-32")
  [ "$m_bk" = "$m_el" ] || { ev "HEAD RELAY FAIL $RUN ${k}k: md5 of the final cf-513bk $m_bk elisa $m_el"; continue; }
  xk "[ -s $R/checkpoints/$name.pth ] && printf 'save %s\nhead %s\n' $R/checkpoints/$name.pth $R/heads/checkpoints/$hn > $R/heads/${k}k.tmp && mv $R/heads/${k}k.tmp $R/heads/${k}k.done && cat $R/heads/${k}k.done" > /dev/null \
    || { ev "HEAD RELAY FAIL $RUN ${k}k: no heads/${k}k.done on cf-513bk"; continue; }
  ev "HEAD END $RUN ${k}k on cf-513bl: $(xl "grep 'HEAD END ${k}k' $R/logs/heads_bl.log | tail -n 1" | cut -c1-25); the final $hn (md5 $m_el) on elisa and on cf-513bk; its 3 scores start on cf-513bk GPU 1"
  # 4. the disk of cf-513bl
  xl "rm -f $R/checkpoints/$name.pth; ls $R/heads/checkpoints/ | grep -E '^${name}_resblock(_r[0-9]+)?_[0-9]+k(_optimizer)?[.]pth\$' | sed 's#^#$R/heads/checkpoints/#' | xargs -r rm -f; df -BG --output=avail /workspace | tail -n 1" | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) relay_bl: ${k}k: the backbone and the numbered head saves left cf-513bl; free disk /"
done
log "end: stops $STOPS"
