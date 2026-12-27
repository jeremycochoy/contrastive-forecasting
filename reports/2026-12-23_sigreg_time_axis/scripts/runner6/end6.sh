#!/bin/bash
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md, "The checks and the end": "Destroy the box right after the last score,
# with no idle time, as end5.sh did"): the end of cf-528i, with no wait for the runner. end5.sh of runner5 for one run (c144),
# 5 stops (heads 10k 20k 40k 60k 80k, scores 15 of 15), the box of box.env and the Tonk entries of runner6. The text of runner5:
# cf#528 L_align 1 (run_brief_lalign1.md, "The checks and the end"; the cf#528 orchestrator, 2026-12-26 03:0x UTC: "Destroy
# cf-528h right after the last score and the md5 and S3 checks, with no idle time"): the end of cf-528h, with no wait for the
# runner. Each step must pass. A failure prints END ABORT and an event, and ends with no destroy (the runner then decides).
#   1. QUEUE END in /workspace/runner5/events.log (jobs5.py), and logs/run.end of each run on the box: heads done 10k 20k 40k
#      80k, scores ok 12 of 12.
#   2. The file FINAL in each elisa run folder: each puller (pull5.sh) makes 2 more polls, the md5 check of each file of elisa
#      against the box (md5_check.txt), then PULL END. Each PULL END: 0 mismatch.
#   3. audit_s3.py of each run: each save of md5_record.tsv is in S3 with the size and the md5 (ETag) of the box: exit 0.
#   4. fetch_box_logs5.sh: the logs of the box outside the run folders, 0 mismatch.
#   5. The final pair of each run to cf-528/permanent/<run>_<tag>_80k_final.pth and _final_optimizer.pth: md5 = md5_record.tsv.
#   6. vastrun-destroy 68034253 cf-528h (the contract of rent5.sh, the label of this runner), then vastrun-status: no row 68034253.
#   7. Tonk: retract the 4 GPU bookings, then the machine cf-528h.
#   setsid -f nohup bash end6.sh >> logs/end5.log 2>&1 < /dev/null
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
PY=/home/jupyter/rnd/.venv/bin/python3; PERM=/home/jupyter/cf_runs/cf-528/permanent
declare -A RUN=([c144]=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k)
TAGS="c144"
TONK_GPU="did:key:z6MkB7nDjtEH5EiiyUArnhzvrbfkNoejDFB9NLZ3TDorwQzy did:key:z6Mk8B4sPY98PrzapnzZBmDSSsYmMdFZo7zenZTNt4qQgCxS"   # GPU 0, GPU 1
TONK_MACHINE=did:key:z6Mk9N6GhL2cGEPWR6bhxmAVTDpN1KYv37cPRVoAtop4d9Xu
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) end6: $*"; }
ev() { echo "$(date -u +%FT%TZ) $LABEL $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "END ABORT (no destroy): $*"; exit 2; }
log "start: wait for QUEUE END on $LABEL"
# 1. the end of the queue, and the heads and scores of each run
miss=0
until xb "grep -q 'QUEUE END' /workspace/runner6/events.log"; do
  if xb "true"; then miss=0; else miss=$((miss + 1)); [ "$miss" -ge 20 ] && fail "no ssh answer of the box for 20 tries"; fi
  sleep 30
done
summary=""
for tag in $TAGS; do
  e=$(xb "cat /workspace/cf528/${RUN[$tag]}/logs/run.end")
  grep -q -F 'heads 10k 20k 40k 60k 80k; scores ok 15 of 15' <<< "$e" || fail "$tag: run.end '$e'"
  summary="$summary $tag: $(cut -d' ' -f2- <<< "$e");"
done
ev "END CHECK 1: QUEUE END;$summary"
# 2. the last copies to elisa and the md5 check of each puller
for tag in $TAGS; do
  pgrep -f "bash pull6.sh $tag\$" > /dev/null || fail "$tag: no puller runs (pull6.sh $tag)"
  date -u +%FT%TZ > "/home/jupyter/cf_runs/cf-528/${RUN[$tag]}/FINAL"
done
end=$(( $(date +%s) + 1800 ))
for tag in $TAGS; do
  until grep -q 'PULL END' "$W/logs/events_elisa_$tag.log"; do
    [ "$(date +%s)" -lt "$end" ] || fail "$tag: no PULL END after 30 min"
    pgrep -f "bash pull6.sh $tag\$" > /dev/null || { sleep 5; grep -q 'PULL END' "$W/logs/events_elisa_$tag.log" || fail "$tag: the puller ended with no PULL END"; }
    sleep 15
  done
  pe=$(grep 'PULL END' "$W/logs/events_elisa_$tag.log" | tail -n 1)
  grep -q -E ' 0 mismatch;' <<< "$pe" || fail "$tag: $pe"
  log "2. $tag: $pe"
done
# 3. each save in S3 with the size and the md5 of the box
for tag in $TAGS; do
  D=/home/jupyter/cf_runs/cf-528/${RUN[$tag]}
  "$PY" "$W/audit_s3.py" "$D" "manual/cf_runs/cf-528/${RUN[$tag]}/ckpt" > "$W/logs/audit_s3_$tag.txt" 2>&1 || fail "$tag: audit_s3.py: $(tail -n 2 "$W/logs/audit_s3_$tag.txt" | paste -sd'|')"
  log "3. $tag: audit_s3.py: $(tail -n 1 "$W/logs/audit_s3_$tag.txt")"
done
# 4. the logs of the box outside the run folders
fb=$(bash "$W/fetch_box_logs6.sh" 2>&1 | tail -n 1)
grep -q -E ' 0 mismatch$' <<< "$fb" || fail "fetch_box_logs6.sh: $fb"
log "4. fetch_box_logs6.sh: $fb"
# 5. the final pairs to permanent names (CLAUDE.md, checkpoint safety rule 1)
for tag in $TAGS; do
  R=${RUN[$tag]}; D=/home/jupyter/cf_runs/cf-528/$R
  # the final pair of the trainer; with no final pair (a SIGTERM of stop_at.sh before it), the 80k pair: the weights of step 80,000
  k=final; [ -e "$D/checkpoints/${R}_final_optimizer.pth" ] || k=80k
  for s in $k ${k}_optimizer; do
    src=$D/checkpoints/${R}_$s.pth; dst=$PERM/${R}_${tag}_80k_${s/80k/final}.pth
    want=$(awk -F'\t' -v f="checkpoints/${R}_$s.pth" '$2 == f {print $4}' "$D/md5_record.tsv" | tail -n 1)
    [ -n "$want" ] || fail "$tag: no md5_record row of ${R}_$s.pth"
    cp -p "$src" "$dst.tmp" && mv "$dst.tmp" "$dst" || fail "$tag: no copy of $src"
    [ "$(md5sum "$dst" | cut -c1-32)" = "$want" ] || fail "$tag: the md5 of $dst is not $want"
  done
  log "5. $tag: the pair ${k} in permanent/ (md5 = md5_record.tsv)"
done
ev "END CHECKS PASS: the last score of the run on elisa; PULL END 0 mismatch; audit_s3 exit 0; box logs $fb; final pairs in permanent/"
# 6. the destroy of my own box
vastrun-status 2>&1 | grep -E "^$ID +$LABEL " > /dev/null || fail "vastrun-status has no row '$ID $LABEL'"
{ date -u +%FT%TZ; echo "$LABEL: the last score of the run on elisa;$summary PULL END 0 mismatch, audit_s3 exit 0, box logs $fb"
  vastrun-destroy "$ID" "$LABEL" 2>&1; echo "vastrun-destroy rc $?"; } >> "$W/logs/destroy_$LABEL.log"
sleep 20
if vastrun-status 2>&1 | grep -q -E "^$ID "; then fail "vastrun-status still lists $ID after vastrun-destroy ($(tail -n 3 "$W/logs/destroy_$LABEL.log" | paste -sd'|'))"; fi
ev "BOX DESTROYED: $(grep -E 'Uptime|Spent' "$W/logs/destroy_$LABEL.log" | tr -s ' ' | paste -sd',')"
# 7. the Tonk entries of this runner
cd /tmp || true
for e in $TONK_GPU; do tonk retract gpu-booking "$e" > /dev/null 2>&1 || tonk retract gpu-booking "$e" > /dev/null 2>&1 || log "7. no retract of gpu-booking $e"; done
tonk retract machine "$TONK_MACHINE" > /dev/null 2>&1 || tonk retract machine "$TONK_MACHINE" > /dev/null 2>&1 || log "7. no retract of machine $TONK_MACHINE"
left=$(tonk query gpu-booking --json 2> /dev/null | grep -c "\"$LABEL\""; tonk query machine --json 2> /dev/null | grep -c "\"$LABEL\"")
ev "TONK: the 2 GPU bookings and the machine retracted (entries of $LABEL left: $(paste -sd'+' <<< "$left"))"
log "end"
