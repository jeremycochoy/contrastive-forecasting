#!/bin/bash
# cf#513, 2026-12-22 (run_ablation_brief.md; condition (4) of the orchestrator, 12:40 UTC): do the rsync passes of cf-513ba
# slow the Hub copy of cf-513ax by more than about 20 %? 2 cycles: 4 min with no pass (PAUSE_RSYNC on cf-513ba; the pause
# starts at the end of the pass that runs), then 4 min with passes. The rate: the per-minute lines of the copy log of
# cf-513ax ("N MB/s in the last minute": received bytes; the passes send from cf-513ax, so they do not add to it). The
# mean of the minutes fully inside each period. ON < 0.8 x OFF: PAUSE_RSYNC stays until the copy of cf-513ax ends.
# v2 (13:0x UTC): cf-513ax wrote its copy log again at a restart (12:57, Xet to HTTP), so v1 lost the lines. v2 keeps each rate line
# of /workspace/logs/copy_gift*.log of cf-513ax as it comes (each 30 s, logs/ax_copy_rate_lines.log, no line twice), and gives the
# means of each cycle too.
#   setsid -f nohup bash pace_ba.sh >> logs/pace_ba.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_ba; L=$W/logs
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
ba() { timeout 60 ssh -n $O -p 33045 root@76.71.90.228 "$@"; }
ax() { timeout 60 ssh -n $O -p 30302 root@76.71.90.228 "$@"; }
log() { echo "$(date -u +%FT%TZ) pace_ba: $*"; }
P=""; RL=$L/ax_copy_rate_lines.log; : > "$RL"
keep() { ax "cat /workspace/logs/copy_gift*.log 2> /dev/null | grep 'MB/s in the last minute'" | cat - "$RL" | sort -u > "$RL.tmp" && mv "$RL.tmp" "$RL"; }
nap() { local t=$(( $(date +%s) + $1 )); while [ "$(date +%s)" -lt "$t" ]; do keep; sleep 30; done; }
for c in 1 2; do
  ba "touch /workspace/logs/PAUSE_RSYNC"
  until ba "pgrep -x rsync > /dev/null" ; [ $? = 1 ]; do sleep 5; done
  off0=$(date +%s); log "cycle $c: OFF from $(date -u +%T) (no rsync process)"; nap 240; off1=$(date +%s)
  ba "rm -f /workspace/logs/PAUSE_RSYNC"; on0=$off1; log "cycle $c: ON from $(date -u +%T)"; nap 240; on1=$(date +%s)
  P="$P $off0:$off1:OFF $on0:$on1:ON"
done
sleep 70; keep
res=$(python3 - "$RL" $P <<'PY'
import sys, datetime as d, re
lines = open(sys.argv[1]).read().splitlines()
pts = []
for s in lines:
    m = re.match(r"(\S+)Z copy: .*, (\d+) MB/s in the last minute", s)
    if m: pts.append((d.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=d.timezone.utc).timestamp(), int(m.group(2))))
out = {"OFF": [], "ON": []}; cyc = []
for p in sys.argv[2:]:
    a, b, k = p.split(":"); a, b = int(a), int(b)
    got = [r for t, r in pts if t - 60 >= a and t <= b]
    out[k] += got; cyc.append(f"{k} {got}")
mo = sum(out["OFF"]) / len(out["OFF"]) if out["OFF"] else 0
mn = sum(out["ON"]) / len(out["ON"]) if out["ON"] else 0
ratio = mn / mo if mo else 0
print(f"cycles: {'; '.join(cyc)}; OFF minutes {out['OFF']} mean {mo:.0f} MB/s; ON minutes {out['ON']} mean {mn:.0f} MB/s; ON/OFF {ratio:.2f}; {'SLOW' if mo and ratio < 0.8 else 'OK'}")
PY
)
log "$res"
if grep -q "SLOW$" <<< "$res"; then
  ba "touch /workspace/logs/PAUSE_RSYNC"
  echo "$(date -u +%FT%TZ) RSYNC PAUSE: the passes slow the Hub copy of cf-513ax by more than 20 % ($res); pause until the end of that copy" >> "$L/events.log"
  until ax "grep -q 'copy: end: rc 0,' /workspace/logs/copy_gift.log"; do sleep 60; done
  ba "rm -f /workspace/logs/PAUSE_RSYNC"; log "the copy of cf-513ax ended: PAUSE_RSYNC removed"
else
  echo "$(date -u +%FT%TZ) RSYNC PACE OK: $res" >> "$L/events.log"
fi
