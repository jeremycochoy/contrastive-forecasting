#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md, "The checks and the end": "Destroy the box right after the last score, with no idle time,
# as end7.sh did: the last score on elisa, each save in S3 (sizes and md5 against the box), then vastrun-destroy by hand, then
# remove your Tonk entries. Send me the cost: the hours, the price and the credit before and after"): end7.sh of runner7 for
# lambda100 on cf-528n, with the queue folder /workspace/runner8 (jobs8.json), pull8.sh, fetch_box_logs8.sh, the final pair to
# permanent/<run>_lambda100_80k_final*.pth, and the Tonk entries of runner8. The text of runner7:
# cf#528 λ=1/10 (run_brief_lambda10.md, "The checks and the end": "Destroy the box right after the last score, with no idle time, as
# end6.sh did: the last score on elisa, each save in S3 (sizes and md5 against the box), then vastrun-destroy by hand, then remove
# your Tonk entries"): the end of cf-528j, with no wait for the runner. end6.sh of runner6 for lambda10, the box of box.env and the
# Tonk entries of runner7. The cost guard of the orchestrator can stop the heads, thus step 1 accepts fewer than 5 heads when
# logs/heads_stopped exists on the box, but each done head must have its 3 scores. Each step must pass; a failure prints END ABORT
# and an event, and ends with no destroy (the runner then decides).
#   1. QUEUE END in /workspace/runner7/events.log (jobs7.py), and logs/run.end of the run on the box: the done heads, 3 scores ok
#      of each; a head for each stop of the run in the jobs7.json of the box (cf-528m: the 80k head only, the order of the cf#528
#      orchestrator, 11:2x UTC), or the heads of the cost guard (logs/heads_stopped).
#   2. The file FINAL in the elisa run folder: the puller (pull7.sh) makes 2 more polls, the md5 check of each file of elisa
#      against the box (md5_check.txt), then PULL END: 0 mismatch.
#   3. audit_s3.py: each save of md5_record.tsv is in S3 with the size and the md5 (ETag) of the box: exit 0.
#   4. fetch_box_logs7.sh: the logs of the box outside the run folder, 0 mismatch.
#   5. The final pair of the trainer to cf-528/permanent/<run>_lambda10_80k_final.pth and _final_optimizer.pth: md5 = md5_record.tsv.
#   6. vastrun-destroy <ID> <LABEL> of box.env (the contract of rent7.sh, the label of this runner), then vastrun-status: no row ID.
#   7. Tonk: retract the GPU booking, then the machine cf-528j.
#   setsid -f nohup bash end7.sh >> logs/end7.log 2>&1 < /dev/null
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
PY=/home/jupyter/rnd/.venv/bin/python3; PERM=/home/jupyter/cf_runs/cf-528/permanent
declare -A RUN=([lambda100]=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k)
TAGS="lambda100"
TONK_GPU="did:key:z6MkCaSu28d1jsbQ1kt6jyHNAXSvRymWo4JawfYw5ffFugSb"   # GPU 0 of cf-528n
TONK_MACHINE=did:key:z6Mk6UtbzswpMqptyPP1H1sAsurEhd6XS1CeE938oGF89XoG
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) end8: $*"; }
ev() { echo "$(date -u +%FT%TZ) $LABEL $*" >> "$W/logs/events_elisa.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "END ABORT (no destroy): $*"; exit 2; }
log "start: wait for QUEUE END on $LABEL"
# 1. the end of the queue, and the heads and scores of the run
miss=0
until xb "grep -q 'QUEUE END' /workspace/runner8/events.log"; do
  if xb "true"; then miss=0; else miss=$((miss + 1)); [ "$miss" -ge 20 ] && fail "no ssh answer of the box for 20 tries"; fi
  sleep 30
done
summary=""
for tag in $TAGS; do
  e=$(xb "cat /workspace/cf528/${RUN[$tag]}/logs/run.end")
  heads=$(sed -n 's/^[^ ]* heads \([^;]*\);.*/\1/p' <<< "$e"); nh=$(wc -w <<< "$heads")
  grep -q -E "; scores ok $((3 * nh)) of $((3 * nh))(;|$)" <<< "$e" || fail "$tag: run.end '$e': not 3 scores ok for each done head"
  [ "$nh" -ge 1 ] || fail "$tag: run.end '$e': no head"
  ns=$(xb "python3 -c \"import json; print(sum(len(r['stops']) for r in json.load(open('/workspace/runner8/jobs8.json'))['runs'] if r['tag'] == '$tag'))\"")
  [ -n "$ns" ] || fail "$tag: no stops in the jobs8.json of the box"
  if [ "$nh" -lt "$ns" ]; then xb "[ -s /workspace/cf528/${RUN[$tag]}/logs/heads_stopped ]" || fail "$tag: run.end '$e': $nh heads of $ns stops and no heads_stopped"; fi
  summary="$summary $tag: $(cut -d' ' -f2- <<< "$e");"
done
ev "END CHECK 1: QUEUE END;$summary"
# 2. the last copies to elisa and the md5 check of the puller
for tag in $TAGS; do
  pgrep -f "bash pull8.sh $tag\$" > /dev/null || fail "$tag: no puller runs (pull8.sh $tag)"
  date -u +%FT%TZ > "/home/jupyter/cf_runs/cf-528/${RUN[$tag]}/FINAL"
done
end=$(( $(date +%s) + 1800 ))
for tag in $TAGS; do
  until grep -q 'PULL END' "$W/logs/events_elisa_$tag.log"; do
    [ "$(date +%s)" -lt "$end" ] || fail "$tag: no PULL END after 30 min"
    pgrep -f "bash pull8.sh $tag\$" > /dev/null || { sleep 5; grep -q 'PULL END' "$W/logs/events_elisa_$tag.log" || fail "$tag: the puller ended with no PULL END"; }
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
# 4. the logs of the box outside the run folder
fb=$(bash "$W/fetch_box_logs8.sh" 2>&1 | tail -n 1)
grep -q -E ' 0 mismatch$' <<< "$fb" || fail "fetch_box_logs8.sh: $fb"
log "4. fetch_box_logs8.sh: $fb"
# 5. the final pair to permanent names (CLAUDE.md, checkpoint safety rule 1)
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
ev "END CHECKS PASS: the last score of the run on elisa; PULL END 0 mismatch; audit_s3 exit 0; box logs $fb; final pair in permanent/"
# 6. the destroy of my own box
vastrun-status 2>&1 | grep -E "^$ID +$LABEL " > /dev/null || fail "vastrun-status has no row '$ID $LABEL'"
{ date -u +%FT%TZ; echo "$LABEL: the last score of the run on elisa;$summary PULL END 0 mismatch, audit_s3 exit 0, box logs $fb"
  vastrun-status 2>&1 | grep -E "^ID|^$ID "
  vastrun-destroy "$ID" "$LABEL" 2>&1; echo "vastrun-destroy rc $?"; } >> "$W/logs/destroy_$LABEL.log"
sleep 20
if vastrun-status 2>&1 | grep -q -E "^$ID "; then fail "vastrun-status still lists $ID after vastrun-destroy ($(tail -n 3 "$W/logs/destroy_$LABEL.log" | paste -sd'|'))"; fi
ev "BOX DESTROYED: $(grep -E 'Uptime|Spent|^'"$ID"' ' "$W/logs/destroy_$LABEL.log" | tr -s ' ' | paste -sd',')"
{ date -u +%FT%TZ; vastrun-balance 2>&1; } > "$W/logs/balance_after.txt"
# 7. the Tonk entries of this runner
cd /tmp || true
for e in $TONK_GPU; do tonk retract gpu-booking "$e" > /dev/null 2>&1 || tonk retract gpu-booking "$e" > /dev/null 2>&1 || log "7. no retract of gpu-booking $e"; done
tonk retract machine "$TONK_MACHINE" > /dev/null 2>&1 || tonk retract machine "$TONK_MACHINE" > /dev/null 2>&1 || log "7. no retract of machine $TONK_MACHINE"
left=$(tonk query gpu-booking --json 2> /dev/null | grep -c "\"$LABEL\""; tonk query machine --json 2> /dev/null | grep -c "\"$LABEL\"")
ev "TONK: the GPU booking and the machine retracted (entries of $LABEL left: $(paste -sd'+' <<< "$left"))"
log "end"
