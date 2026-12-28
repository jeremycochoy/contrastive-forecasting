#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md: "If the box stops, rent the next offer and resume the trainer from its last save
# (--resume). Write the step of the resume in the notes"): resume7.sh of runner7 for lambda100 (pull8.sh, the log prefix resume8).
# The text of runner7:
# cf#528 λ=1/10: the run folder of a new box after a stop of the old box (the cf#528 orchestrator, 2026-12-27 10:4x UTC: "A new rule
# for a stop of the box: move at once to the next offer, and resume from the last save on elisa or in S3. Write the step of each
# resume in the notes"). Before this script: the old box is destroyed (its box.env in logs/<old label>/), rent7.sh has written the
# box.env of the new box, setup_box7.sh and the GPU tests and the hash check have passed (as for cf-528k).
#   1. The elisa mirror of the run folder (pull7.sh) to /workspace/cf528/<run> of the new box: each file (the saves, the heads,
#      the scores, the logs), with the md5 of the tree on both sides (no record files of the puller).
#   2. The state of the jobs that the stop ended, on the new box: the file go and trainer.pid (start7r.sh writes go again);
#      logs/trainer.gpu when the trainer has no logs/trainer.end (thus jobs7.py starts the trainer again: supervise.sh then
#      resumes from the newest whole save, and the trainer writes <run>_r<n>_*); each claim of a head with no heads/<k>k.done and
#      each claim of a score with no eval/<k>k/<label>_<sha8>/end "ok" (the job starts again from its start: a head of
#      follow_heads.sh, a score with --resume of score_one.sh). The removed files go to logs/resume_<UTC>/ of the run folder.
#   3. It prints the newest whole save of the elisa mirror (the step of the resume).
#   bash resume7.sh >> logs/resume7.log 2>&1
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$W/box.env" || exit 2
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
D=/home/jupyter/cf_runs/cf-528/$RUN; H=/workspace/cf528/$RUN; SHA=33e5df3d
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) resume8: $*"; }
OWN='^\./(md5_record\.tsv|s3_record\.tsv|FINAL|md5_check\.txt|no_load\.txt)$'
SUMS="find . -type f ! -path '*/__pycache__/*' | grep -v -E '$OWN' | LC_ALL=C sort | xargs -d '\n' md5sum | md5sum | cut -c1-32"
[ -d "$D" ] || { log "ABORT: no elisa mirror $D"; exit 2; }
pgrep -f "bash pull8.sh lambda100\$" > /dev/null && { log "ABORT: a puller runs (stop it first: it polls the old box)"; exit 2; }
xb "[ ! -e $H ]" || { log "ABORT: $H exists on the new box"; exit 2; }
# the newest whole save of the elisa mirror (both files, in md5_record.tsv)
newest=$(cd "$D/checkpoints" && ls -1 | grep -E "^${RUN}(_r[0-9]+)?_[0-9]+k\.pth$" | while read -r f; do
  o=${f%.pth}_optimizer.pth; [ -e "$o" ] || continue
  grep -q -F "	checkpoints/$f	" "$D/md5_record.tsv" && grep -q -F "	checkpoints/$o	" "$D/md5_record.tsv" || continue
  k=$(sed -E 's/.*_([0-9]+)k\.pth$/\1/' <<< "$f"); r=$(sed -n -E 's/.*_r([0-9]+)_[0-9]+k\.pth$/\1/p' <<< "$f"); echo "$k ${r:-1} $f"
done | sort -n -k1,1 -k2,2 | tail -n 1)
log "the newest whole save on elisa: ${newest:-none} (the step of the resume: ${newest%% *}k)"
# 1. the mirror to the new box
xb "mkdir -p /workspace/cf528" && timeout 1800 rsync -a --exclude='md5_record.tsv' --exclude='s3_record.tsv' --exclude='FINAL' \
  --exclude='md5_check.txt' --exclude='no_load.txt' -e "ssh -p $P $O" "$D/" "$B:$H/" < /dev/null || { log "ABORT: rsync of the mirror"; exit 2; }
a=$(cd "$D" && bash -c "$SUMS"); b=$(T=600 xb "cd $H && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || { log "ABORT: the md5 of the tree: elisa $a, box $b"; exit 2; }
log "1. $H: the elisa mirror, md5 of the tree $a on both sides"
# 2. the state of the jobs that the stop ended
T=300 xb "cd $H && set -u && A=logs/resume_\$(date -u +%Y%m%dT%H%M%SZ) && mkdir -p \$A && moved='' &&
  for f in go trainer.pid; do [ -e \$f ] && mv \$f \$A/ && moved=\"\$moved \$f\"; done
  if [ -e logs/trainer.gpu ] && [ ! -e logs/trainer.end ]; then mv logs/trainer.gpu \$A/ && moved=\"\$moved logs/trainer.gpu\"; fi
  for c in logs/claims/head_*k; do [ -e \"\$c\" ] || continue; k=\${c##*/head_}; [ -s heads/\$k.done ] || { mv \$c \$A/ && moved=\"\$moved \$c\"; }; done
  for c in logs/claims/score_*; do [ -e \"\$c\" ] || continue; n=\${c##*/score_}; k=\${n%%_*}; l=\${n#*_}; [ \"\$(cat eval/\$k/\${l}_$SHA/end 2> /dev/null)\" = ok ] || { mv \$c \$A/ && moved=\"\$moved \$c\"; }; done
  echo \"moved to \$A:\${moved:- nothing}\""
log "end"
