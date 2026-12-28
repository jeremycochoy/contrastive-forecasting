#!/bin/bash
# cf#528 λ=1/100: head_saves7.sh of runner7 for the 80k head of lambda100 on cf-528n (the folder runner8/head_saves/, the queue
# folder /workspace/runner8). The numbered saves of the head (heads/checkpoints/<head>_<k>k.pth and _optimizer.pth) to elisa, for
# a resume of the head after a stop of the box. The text of runner7:
# cf#528 λ=1/10 (the cf#528 orchestrator, 11:2x UTC: "A head after a stop: resume it from its newest save, not from step 0"): the
# numbered saves of the heads (heads/checkpoints/<head>_<k>k.pth and _optimizer.pth; train_head.py --save-every 5000) to elisa.
# pull7.sh copies only the final pair of each head, thus after a stop of the box a head could only start again from step 0.
# Each 600 s: rsync of these files (no _final) to runner7/head_saves/ (rsync writes a temporary name, then renames), then the md5
# of each file on both sides (logs/head_saves_md5.txt). Outside the elisa run mirror: the records and the S3 audit of pull7.sh do
# not change. It ends at the file QUEUE END of the queue, or when the box gives no answer for 30 min.
#   setsid -f nohup bash head_saves7.sh >> logs/head_saves7.log 2>&1 < /dev/null
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$W/box.env" || exit 2
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
H=/workspace/cf528/$RUN; D=$W/head_saves; mkdir -p "$D"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) head_saves8: $*"; }
miss=0
log "start: $LABEL $H/heads/checkpoints/*_[0-9]*k*.pth to $D"
while :; do
  if timeout 600 rsync -a --include='*_[0-9]*k.pth' --include='*_[0-9]*k_optimizer.pth' --exclude='*' -e "ssh -p $P $O" \
      "$B:$H/heads/checkpoints/" "$D/" < /dev/null 2> /dev/null; then
    miss=0
    box=$(timeout 300 ssh -n $O -p "$P" "$B" "cd $H/heads/checkpoints 2> /dev/null && md5sum *_[0-9]*k.pth *_[0-9]*k_optimizer.pth 2> /dev/null")
    bad=0; n=0
    while read -r m f; do [ -n "$f" ] || continue; n=$((n + 1)); [ "$(md5sum "$D/$f" 2> /dev/null | cut -c1-32)" = "$m" ] || bad=$((bad + 1)); done <<< "$box"
    echo "$(date -u +%FT%TZ) $n files on the box, $bad with another md5 on elisa (a file in write: the next pass)" > "$W/logs/head_saves_md5.txt"
    log "pass: $(ls "$D" | wc -l) files on elisa; $(cat "$W/logs/head_saves_md5.txt" | cut -d' ' -f2-)"
  else
    miss=$((miss + 1)); log "no answer of the box ($miss)"; [ "$miss" -ge 3 ] && { log "end: no answer for 30 min"; exit 1; }
  fi
  timeout 60 ssh -n $O -p "$P" "$B" "grep -q 'QUEUE END' /workspace/runner8/events.log" && { log "end: QUEUE END"; exit 0; }
  sleep 600
done
