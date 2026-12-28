#!/bin/bash
# cf#528 λ=1/100: the gate of the 80k scores (the cf#528 orchestrator, 2026-12-28 13:5x UTC: "(1) right after the 80k head ends, copy
# the head to elisa and to S3, before the scores; (2) before the scores, read the credit. If it is below the cost of the 3 scores +
# the end + 0.3 USD, send me the numbers and start the scores anyway"). On elisa, from the start of the trainer:
#   1. It waits for heads/80k.done on the box (follow_heads.sh writes it after the final pair of the head), a check each 30 s.
#   2. It writes KICK in the elisa run folder (pull8.sh then polls at once; again each 30 s), and waits for the rows of the final pair of the head
#      (the file of heads/80k.done and its _optimizer.pth) in md5_record.tsv (the md5 of elisa = the md5 of the box) and in
#      s3_record.tsv (the size and the ETag of S3 = elisa).
#   3. The credit (vastrun-balance, vastrun-status): the cost of the 3 scores and the end at the price of the box (SCORES_H +
#      END_H hours), + 0.3 USD. A credit below that: the event CREDIT LOW (the runner sends the numbers). The scores start anyway.
#   4. heads/80k.scores_go on the box (a temporary name, then mv): jobs8.py then starts the 3 scores. The event SCORES GO.
#   setsid -f nohup bash scores_gate8.sh >> logs/scores_gate8.log 2>&1 < /dev/null
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
H=/workspace/cf528/$RUN; D=/home/jupyter/cf_runs/cf-528/$RUN; PREFIX=manual/cf_runs/cf-528/$RUN/ckpt; K=80
PRICE=0.9519; SCORES_H=0.25; END_H=0.15
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) scores_gate8: $*"; }
ev() { echo "$(date -u +%FT%TZ) $LABEL $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
log "start: wait for heads/${K}k.done of $LABEL"
# 1. the end of the head
done_txt=""
until [ -n "$done_txt" ]; do sleep 30; done_txt=$(xb "cat $H/heads/${K}k.done 2> /dev/null"); done
head=$(sed -n 's/^head //p' <<< "$done_txt"); [ -n "$head" ] || { ev "SCORES GATE PROBLEM: heads/${K}k.done has no head line: $done_txt"; exit 2; }
f1=heads/checkpoints/$(basename "$head"); f2=${f1%_final.pth}_final_optimizer.pth
log "1. heads/${K}k.done: $head; the pair $f1, $f2"
# 2. the copies to elisa and S3
touch "$D/KICK"; t0=$(date +%s)
ok() { cut -f2 "$D/md5_record.tsv" | grep -x -F -- "$1" > /dev/null && cut -f2 "$D/s3_record.tsv" | grep -x -F -- "$PREFIX/$(basename "$1")" > /dev/null; }
until ok "$f1" && ok "$f2"; do
  [ $(( $(date +%s) - t0 )) -lt 1200 ] || { ev "SCORES GATE PROBLEM: the head pair is not on elisa and in S3 after 20 min (the scores wait; see pull_lambda100.log)"; exit 2; }
  sleep 30
  [ -e "$D/KICK" ] || touch "$D/KICK"   # the puller copies a file 30 s or more after its last write: one more poll
done
m1=$(awk -F'\t' -v f="$f1" '$2 == f {print $4}' "$D/md5_record.tsv" | tail -n 1); m2=$(awk -F'\t' -v f="$f2" '$2 == f {print $4}' "$D/md5_record.tsv" | tail -n 1)
log "2. the head pair on elisa (md5 = box: $m1, $m2) and in S3 (size and ETag = elisa), $(( $(date +%s) - t0 )) s after the end of the head"
# 3. the credit
{ date -u +%FT%TZ; vastrun-balance 2>&1; vastrun-status 2>&1; } > "$W/logs/balance_before_scores.txt"
cr=$(python3 - "$W/logs/balance_before_scores.txt" "$PRICE" "$SCORES_H" "$END_H" "$ID" <<'PY'
import re, sys
text = open(sys.argv[1]).read(); price, sh, eh, me = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
credit = float(re.search(r"Credit:\s+\$(-?[0-9.]+)", text).group(1))
others = sum(float(m.group(2)) for m in re.finditer(r"^(\d+)\s+\S+\s+running\s.*?\$([0-9.]+)\s+\$[0-9.]+", text, re.M) if m.group(1) != me)
need = (sh + eh) * price + 0.3
print(f"{'LOW' if credit < need else 'OK'} credit {credit:.2f} USD; the 3 scores {sh} h + the end {eh} h at {price} USD/h + 0.3 USD = "
      f"{need:.2f} USD; the other boxes {others:.4f} USD/h ({(sh + eh) * others:.2f} USD in that time)")
PY
)
log "3. $cr"
[ "${cr%% *}" = OK ] || ev "CREDIT LOW before the scores (the scores start anyway): ${cr#* }"
# 4. the gate of the scores
xb "printf '%s head %s on elisa and in S3\n' \"\$(date -u +%FT%TZ)\" '$f1' > $H/heads/${K}k.scores_go.tmp && mv $H/heads/${K}k.scores_go.tmp $H/heads/${K}k.scores_go && cat $H/heads/${K}k.scores_go" \
  || { ev "SCORES GATE PROBLEM: no write of heads/${K}k.scores_go on the box"; exit 2; }
ev "SCORES GO ${K}k: the head pair on elisa (md5 = box) and in S3 (size and ETag); ${cr#* }"
log "end"
