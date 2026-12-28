#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md: "Read the credit ... before the trainer and before the head", and "before each new step
# that adds hours (the trainer start, the head, a new box), compute the total so far and the total at the end"). jobs8.py starts
# the 80k head in the loop of the trainer end, thus this watcher of elisa reads the credit at the 80k save of the trainer (the
# trainer ends after it): a check each 30 s for checkpoints/<run>_80k_optimizer.pth on the box. Then vastrun-balance and
# vastrun-status (logs/balance_before_head.txt), the USD so far (EXTRA_USD + this box from RENT at PRICE), and the total at the
# end (+ the head 1.15 h, the 3 scores 0.25 h, the end 0.15 h). One event CREDIT before the head (wait8.sh wakes the runner).
# The cost guard of jobs8.py (limit 5.5 USD) still decides the start of the head.
#   [EXTRA_USD=0] [PRICE=0.9519] [RENT=2026-12-28T13:48:06Z] setsid -f nohup bash credit_head8.sh >> logs/credit_head8.log 2>&1 < /dev/null
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
H=/workspace/cf528/$RUN; PRICE=${PRICE:-0.9519}; RENT=${RENT:-2026-12-28T13:48:06Z}; EXTRA_USD=${EXTRA_USD:-0}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) credit_head8: $*"; }
ev() { echo "$(date -u +%FT%TZ) $LABEL $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
log "start: wait for the 80k save of $LABEL"
until timeout 60 ssh -n $O -p "$P" "$B" "ls $H/checkpoints/${RUN}*_80k_optimizer.pth" > /dev/null 2>&1; do sleep 30; done
{ date -u +%FT%TZ; vastrun-balance 2>&1; vastrun-status 2>&1; } > "$W/logs/balance_before_head.txt"
fc=$(python3 - "$W/logs/balance_before_head.txt" "$PRICE" "$RENT" "$ID" "$EXTRA_USD" <<'PY'
import calendar, re, sys, time
text = open(sys.argv[1]).read(); price, me, extra = float(sys.argv[2]), sys.argv[4], float(sys.argv[5])
credit = float(re.search(r"Credit:\s+\$(-?[0-9.]+)", text).group(1))
others = sum(float(m.group(2)) for m in re.finditer(r"^(\d+)\s+\S+\s+running\s.*?\$([0-9.]+)\s+\$[0-9.]+", text, re.M) if m.group(1) != me)
now = time.time(); rent = calendar.timegm(time.strptime(sys.argv[3], "%Y-%m-%dT%H:%M:%SZ"))
so_far = extra + (now - rent) / 3600 * price
left_h = 15000 / 3.78 / 3600 + 0.05 + 0.25 + 0.15
print(f"credit {credit:.2f} USD; so far {so_far:.2f} USD ({(now - rent) / 3600:.2f} h at {price} USD/h); the rest {left_h:.2f} h (head 1.15 h, "
      f"scores 0.25 h, end 0.15 h): total at the end {so_far + left_h * price:.2f} USD (limit 5.5); other boxes {others:.4f} USD/h: "
      f"credit at the end {credit - left_h * (price + others):.2f} USD")
PY
)
ev "CREDIT before the head: $fc"
log "end"
