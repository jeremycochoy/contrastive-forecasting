#!/bin/bash
# cf#513, 2026-12-25 (Plan B of the orchestrator, about 18:00 UTC): the end of cf-513bm after the 130k head. In order: wait for HEAD END 130k in
# logs/heads_bm.log; the head final (and its optimizer file and losses CSV) to elisa, md5 of the final on both sides (the file HEAD_MD5:
# scores_130k_elisa.sh then starts the scores); the head finals of the box to S3 (s3_box_copy.py copy --heads, the ETag checked); the S3 check
# of the box (s3_complete_check.py, logs/s3_complete_check_cf-513bm.txt); the last copies of logs/ (to $CF/<run>/logs_box/), results/,
# eval/ and heads/ (the .done files) to elisa and the md5 of each such file on both sides. The event BM READY (or BM RELEASE FAIL).
#   setsid -f nohup bash release_bm.sh >> logs/release_bm.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN; R=$H/$RUN
BM=root@199.126.134.31; PM=46920
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
XS="ssh -p $PM $O"
xm() { timeout "${T:-120}" ssh -n $O -p "$PM" "$BM" "$@"; }
log() { echo "$(date -u +%FT%TZ) release_bm: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { ev "BM RELEASE FAIL $RUN: $*"; exit 2; }
rs() { local t; for t in 1 2 3; do timeout 900 rsync -a "$@" < /dev/null && return 0; sleep 20; done; return 1; }
until xm "grep -q 'HEAD END 130k' $R/logs/heads_bm.log" 2> /dev/null; do
  xm "grep -q 'HEAD FAILED 130k' $R/logs/heads_bm.log" 2> /dev/null && fail "HEAD FAILED 130k"
  sleep 60
done
head=$(xm "sed -n 's/^head //p' $R/heads/130k.done"); hn=$(basename "$head"); base=${hn%_final.pth}
[ -n "$head" ] || fail "no heads/130k.done"
mkdir -p "$E/heads/checkpoints"
rs -e "$XS" "$BM:$head" "$BM:${head%.pth}_optimizer.pth" "$BM:$R/heads/checkpoints/${base}_losses.csv" "$E/heads/checkpoints/" || fail "no copy of the head final"
m_bm=$(xm "md5sum < $head | cut -c1-32"); m_el=$(md5sum < "$E/heads/checkpoints/$hn" | cut -c1-32)
[ -n "$m_bm" ] && [ "$m_bm" = "$m_el" ] || fail "md5 of the head final: cf-513bm $m_bm, elisa $m_el"
echo "$m_el" > "$W/HEAD_MD5"
log "the head final $hn on elisa: md5 $m_el = cf-513bm"
for t in 1 2 3; do
  T=1300 timeout 1300 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" copy "$RUN" "$BM" "$PM" --stops "$(seq -s ' ' 5 5 130)" --box-h "$H" \
    --record "$E/s3_box_record.tsv" --card cf-513 --keep-optimizer 10,20,40,80,130 --every-save --folder checkpoints --heads --no-cleanup > "$L/s3_heads_bm.log" 2>&1 && break
  sleep 30
done
grep -q -F "/heads/$hn" "$E/s3_box_record.tsv" || fail "the 130k head final is not in the S3 record"
log "the head finals in S3: $(grep -c '/heads/' "$E/s3_box_record.tsv") head records"
for t in 1 2 3; do
  T=1300 timeout 1300 "$PY" "$CF/tools_sigrege01/s3_complete_check.py" "$RUN" "$BM" "$PM" --stops "$(seq -s ' ' 40 5 130)" --keep-optimizer "40 80" > "$L/s3_complete_check_cf-513bm.txt" 2>&1
  grep -q -E "COMPLETE" "$L/s3_complete_check_cf-513bm.txt" && break
  sleep 30
done
log "S3 check: $(tail -n 1 "$L/s3_complete_check_cf-513bm.txt")"
rs -e "$XS" "$BM:$R/logs/" "$E/logs_box/" || fail "no copy of logs/"
rs -e "$XS" "$BM:$R/results/" "$E/results_box/" || fail "no copy of results/"
rs --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --include='end' --exclude='*' -e "$XS" "$BM:$R/eval/" "$E/eval/" || fail "no copy of eval/"
mkdir -p "$E/heads_done_bm"; rs -e "$XS" "$BM:$R/heads/*.done" "$E/heads_done_bm/" || fail "no copy of the .done files"
rs --exclude='*.pth' -e "$XS" "$BM:$R/checkpoints/" "$E/checkpoints/" || fail "no copy of the losses CSV"
out=$(xm "cd $R && md5sum logs/* results/* heads/*.done checkpoints/*_losses.csv eval/*/*/gift_eval_results/* eval/*/*/score.log 2> /dev/null | sed 's#  # #'")
bad=0; n=0
while read -r m f; do
  [ -n "$f" ] || continue; n=$((n + 1))
  case $f in logs/*) l=$E/logs_box/${f#logs/};; results/*) l=$E/results_box/${f#results/};; heads/*.done) l=$E/heads_done_bm/${f#heads/};; *) l=$E/$f;; esac
  [ -f "$l" ] && [ "$(md5sum < "$l" | cut -c1-32)" = "$m" ] || { log "DIFFERS or missing on elisa: $f"; bad=$((bad + 1)); }
done <<< "$out"
log "elisa = cf-513bm for $((n - bad)) of $n files"
ev "BM READY $RUN: the 130k head final on elisa and in S3 (md5 $m_el); $(tail -n 1 "$L/s3_complete_check_cf-513bm.txt" | cut -c1-120); elisa = cf-513bm for $((n - bad)) of $n files (logs, results, eval, .done, losses CSV)"
