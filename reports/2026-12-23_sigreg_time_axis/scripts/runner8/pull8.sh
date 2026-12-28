#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md: "Copy each save (1k, 5k, 10k, 20k, 40k, 60k, 80k) to elisa at once
# (/home/jupyter/cf_runs/cf-528/<run>/checkpoints/) ... Each save also goes to s3://model.artifacts/manual/cf_runs/cf-528/<run>/ at
# once"): the copies of the run folder of lambda100 on cf-528n to elisa, then to S3. pull7.sh of runner7 with the tag lambda100
# (the prefix <run>/ckpt/ of the cf#528 runs), and one change: a file KICK in the elisa run folder (scores_gate8.sh writes it when
# the 80k head ends: the cf#528 orchestrator, "right after the 80k head ends, copy the head to elisa and to S3, before the
# scores") ends the wait between 2 polls (a check each 10 s). The poll removes KICK. The text of runner7:
# cf#528 λ=1/10 (run_brief_lambda10.md): the copies of the run folder of lambda10 on cf-528j to elisa, then to S3. pull6.sh of
# runner6 with the tag lambda10, unchanged else (the brief: "Copy the saves of 1k, 5k and each stop to elisa at once
# (/home/jupyter/cf_runs/cf-528/<run>/checkpoints/) ... Each save also goes to s3://model.artifacts/manual/cf_runs/cf-528/<run>/":
# the prefix <run>/ckpt/ of the cf#528 runs). The cost guard can stop the heads; the saves of each stop still come here and to S3.
# The text of runner6:
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): the copies of the run folder of c144 on cf-528i to elisa, then to S3.
# pull5.sh of runner5 with the tag c144 and the host of box.env: /workspace/cf528/<run> to /home/jupyter/cf_runs/cf-528/<run>/,
# each save to s3://model.artifacts/manual/cf_runs/cf-528/<run>/ckpt/ (the layout of the cf#528 runs), a poll each 120 s (the
# brief: the saves of 1k, 5k and each stop to elisa at once). The text of runner5:
# cf#528 L_align 1 (run_brief_lalign1.md): the copies of one run folder of cf-528h to elisa, then to S3. pull4.sh of runner4
# with the tags 3sphere1 and 3clean1: /workspace/cf528/<run> to /home/jupyter/cf_runs/cf-528/<run>/, each save to
# s3://model.artifacts/manual/cf_runs/cf-528/<run>/ckpt/ (the layout of the cf#528 runs), a poll each 120 s (the brief: the 1k
# and 5k saves and each stop to elisa at once). The text of runner4:
# cf#528 4 runs (run_brief_4runs.md): the copies of one run folder of cf-528e to elisa, then to S3. pull.sh of run 3c (and of
# runs 1 to 3b) for the 4 runs, with the tag as the argument:
#   3sphere: /workspace/cf528/<run 3b> to /home/jupyter/cf_runs/cf-528/3sphere_cf-528e/ (the folder of run 3b keeps the
#            files of cf-528d), saves to s3://model.artifacts/manual/cf_runs/cf-528/<run 3b>/ckpt/ (the prefix of run 3b).
#   lrep, mup (cf#513): /workspace/cf513/<run> to /home/jupyter/cf_runs/cf-513/<run>/, saves to
#            s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/ (the layout of the cf#513 runs), and each score file
#            (results/score_*.txt) also to /home/jupyter/cf_runs/cf-513/<run>/results_box/ (the brief).
#   3clean:  /workspace/cf528/<run 3d> to /home/jupyter/cf_runs/cf-528/<run 3d>/, saves to s3://.../cf-528/<run 3d>/ckpt/.
# The text of run 3c:
# Each POLL seconds (300):
#   1. rsync of each file of the run folder of the box but the .pth files, to $D (rsync writes a temporary name, then renames).
#   2. Each .pth of checkpoints/ (each save and its optimizer file) and each head final and its optimizer file of
#      heads/checkpoints/, 30 s or more after its last write: scp to <name>.tmp; the size and the md5 of the elisa file = those
#      of the box file (md5sum on the box); then mv. md5_record.tsv: UTC time, the file, the size, the md5.
#   3. Each file of 2. that loads (torch.load on the CPU) to s3://model.artifacts/manual/cf_runs/cf-528/<run>/ckpt/<name> from
#      elisa (the box has no AWS credentials): s3_put.py (one PUT; the size and the ETag of the object = the size and the md5
#      of elisa). s3_record.tsv. A file that does not load goes to no_load.txt, with an event.
# The file $D/FINAL (the runner writes it after the end of the queue) gives one last pass, then the md5 check of each file of
# $D against the box (md5_check.txt), then the end. CHECK_ONLY=1: the md5 check only. The lines "EVENT ..." also go to
# logs/events_elisa.log of this folder.
#   setsid -f nohup bash pull7.sh <tag> >> logs/pull_<tag>.log 2>&1 < /dev/null
#   (runner8: setsid -f nohup bash pull8.sh lambda100 >> logs/pull_lambda100.log 2>&1 < /dev/null)
set -uo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG=${1:?}
source "$W/box.env" || exit 2; B=${BOX:-$B}; P=${BOX_PORT:-$P}
R3B=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k
case $TAG in
  lambda100) RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k ;;
  *) echo "tag: lambda100"; exit 2 ;;
esac
H=/workspace/cf528/$RUN; D=/home/jupyter/cf_runs/cf-528/$RUN; PREFIX=manual/cf_runs/cf-528/$RUN/ckpt
# cf-528f (the 7 cf#513 heads, 19:xx UTC): PULL_D=<the elisa mirror of that box> (not the folder of the cf-528e copy); the score
# files still go to the main results_box/ of the run (RESULTS_BOX).
D=${PULL_D:-$D}; RB=${RESULTS_BOX:-$D/results_box}
PY=/home/jupyter/rnd/.venv/bin/python3
POLL=${POLL:-120}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) pull $TAG: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$W/logs/events_elisa_$TAG.log"; log "EVENT $*"; }
mkdir -p "$D" "$W/logs"
touch "$D/md5_record.tsv" "$D/s3_record.tsv"
# run 3: grep with no -q reads all its input. With -q and pipefail, an early match can give cut a SIGPIPE, thus a false
# "not recorded" (run 2: 4 saves copied a second time, with the same md5).
recorded() { cut -f2 "$D/md5_record.tsv" | grep -x -F -- "$1" > /dev/null; }
in_s3() { cut -f2 "$D/s3_record.tsv" | grep -x -F -- "$PREFIX/$(basename "$1")" > /dev/null; }
poll() {
  local list f size mt now m e r
  rm -f "$D/KICK"   # runner8: a poll now
  timeout 900 rsync -a --exclude='*.pth' --exclude='__pycache__' -e "ssh -p $P $O" "$B:$H/" "$D/" < /dev/null \
    || log "rsync of the other files: rc $?"
  list=$(T=300 xb "cd $H && now=\$(date +%s) && for f in checkpoints/*.pth heads/checkpoints/*_final.pth heads/checkpoints/*_final_optimizer.pth; do [ -e \"\$f\" ] && echo \"\$f \$(stat -c '%s %Y' \"\$f\") \$now\"; done; echo listed")
  grep -q -x listed <<< "$list" || { log "no list of the .pth files of the box"; return 1; }
  while read -r f size mt now; do
    [ -n "$f" ] && [ "$f" != listed ] || continue
    if ! recorded "$f"; then
      [ $((now - mt)) -ge 30 ] || continue
      m=$(T=300 xb "md5sum $H/$f" | cut -c1-32)
      mkdir -p "$(dirname "$D/$f")"
      timeout 600 scp -q -P "$P" $O "$B:$H/$f" "$D/$f.tmp" < /dev/null || { log "scp $f: rc $?"; rm -f "$D/$f.tmp"; continue; }
      e=$(md5sum "$D/$f.tmp" | cut -c1-32)
      if [ -n "$m" ] && [ "$m" = "$e" ] && [ "$(stat -c %s "$D/$f.tmp")" = "$size" ]; then
        mv "$D/$f.tmp" "$D/$f"; printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$f" "$size" "$m" >> "$D/md5_record.tsv"
      else
        log "$f: md5 of the box '$m', of elisa '$e' (size $size): no copy"; rm -f "$D/$f.tmp"; continue
      fi
    fi
    in_s3 "$f" && continue
    if ! OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$PY" -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$D/$f" > /dev/null 2>&1; then
      grep -q -x -F -- "$f" "$D/no_load.txt" 2> /dev/null || { echo "$f" >> "$D/no_load.txt"; ev "COPY PROBLEM $f: the file does not load (torch.load): not in S3"; }
      continue
    fi
    if r=$("$PY" "$W/s3_put.py" "$D/$f" "$PREFIX/$(basename "$f")" 2>&1); then
      echo "$r" >> "$D/s3_record.tsv"; ev "COPY $f: elisa md5 = box md5 ($(grep -F -- "	$f	" "$D/md5_record.tsv" | tail -n 1 | cut -f4)); S3 size and ETag = elisa"
    else
      ev "COPY PROBLEM $f: S3: $(tail -n 1 <<< "$r" | cut -c1-300)"
    fi
  done <<< "$list"
  if [ "$TAG" = lrep ] || [ "$TAG" = mup ]; then   # the brief: each score file to <run>/results_box/ on elisa
    mkdir -p "$RB"
    for f in "$D"/results/score_*.txt; do
      [ -s "$f" ] || continue
      t=$RB/$(basename "$f")
      cmp -s "$f" "$t" && continue
      cp -p "$f" "$t.tmp" && mv "$t.tmp" "$t" && ev "SCORE FILE $(basename "$f") to results_box/: $(grep -E '^GM-(MASE|CRPS)' "$f" | head -n 2 | paste -sd' ')"
    done
  fi
  log "poll: $(wc -l < "$D/md5_record.tsv") .pth files on elisa, $(wc -l < "$D/s3_record.tsv") in S3"
}
final_check() {  # the md5 of each file of $D (but the records of this script) against the same file of the box
  local own='^\./(md5_record\.tsv|s3_record\.tsv|FINAL|KICK|md5_check\.txt|no_load\.txt|results_box/.*)$' box ela bad
  ela=$(cd "$D" && find . -type f ! -path '*/__pycache__/*' | grep -v -E "$own" | LC_ALL=C sort)
  box=$(T=900 xb "cd $H && find . -type f ! -path '*/__pycache__/*' | LC_ALL=C sort | xargs -d '\n' md5sum")
  {
    echo "$(date -u +%FT%TZ) the md5 of each file of $D against the box ($H)"
    bad=0
    while read -r f; do
      a=$(cd "$D" && md5sum "$f" | cut -c1-32); b=$(grep -F -- "  $f" <<< "$box" | awk -v f="$f" '$2 == f {print $1}')
      if [ -n "$b" ] && [ "$a" = "$b" ]; then echo "ok $a $f"; else echo "MISMATCH elisa $a box ${b:-none} $f"; bad=$((bad + 1)); fi
    done <<< "$ela"
    echo "files on the box, not on elisa (by rule: the numbered saves of the heads):"
    comm -13 <(sed 's#^\./##' <<< "$ela" | sort) <(awk '{print $2}' <<< "$box" | sed 's#^\./##' | sort) | sed 's/^/  /'
    echo "$(grep -c . <<< "$ela") files on elisa, $bad mismatch"
  } > "$D/md5_check.txt"
  tail -n 1 "$D/md5_check.txt"
}
if [ "${CHECK_ONLY:-0}" = 1 ]; then final_check; exit 0; fi   # CHECK_ONLY=1: the md5 check only
log "start: $H of $LABEL to $D, then the .pth files to s3://model.artifacts/$PREFIX/; a poll each $POLL s"
while :; do
  poll
  if [ -e "$D/FINAL" ]; then
    poll; poll
    ev "PULL END: $(final_check); $(wc -l < "$D/md5_record.tsv") .pth files on elisa, $(wc -l < "$D/s3_record.tsv") in S3"
    exit 0
  fi
  for i in $(seq 1 $((POLL / 10))); do [ -e "$D/KICK" ] && break; sleep 10; done   # runner8: KICK ends the wait
done
