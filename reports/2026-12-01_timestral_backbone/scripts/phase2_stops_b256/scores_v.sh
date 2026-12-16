#!/bin/bash
# cf#513, 2026-12-16, run_phase2_stops_brief.md: the score dispatcher of cf-513v. cf-513v trains its own head first (the
# phase-2 10k head: its follower writes heads/10k.done, and the score loop of phase 2 makes its 3 scores). Then, for each
# stop of the queue whose head trained on cf-513aj, in order:
#   1. wait for the head final and its optimizer file in S3 (the S3 record of the run), and for no head on cf-513v;
#   2. the save pair from S3 (seed_save_to_head_box.py) and the head final from S3 (seed_head_to_box.py), each file
#      through .part with md5 = ETag;
#   3. heads/<k>k.done on cf-513v ("save <path>", "head <path>"): the score loop of the run makes the 3 scores
#      (score.env: code_3c5e53e4, the contexts 32,768, 8,192 and 1,024; one score at one time on the box);
#   4. the score loop of the run runs on cf-513v (Task B: its run folder first, with the md5 of the tree);
#   5. pull_head_v3.sh <k> (the 3 scores to elisa with the 97-row check; an event line at the end).
# The events go to logs/events.log. A failure prints ABORT and ends.
#   [QUEUE="<run>:<k> ..."] setsid -f nohup bash scores_v.sh >> logs/scores_v.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k
V=root@180.189.55.43; VP=27377; LABEL=cf-513v
QUEUE="${QUEUE:-$P2:20 $P2:40 $P2:60 $B:10 $B:20 $B:40 $B:60 $B:80}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xv() { timeout "${T:-120}" ssh -n $O -p "$VP" "$V" "$@"; }
log() { echo "$(date -u +%FT%TZ) scores_v: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "scores_v ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
short() { [ "$1" = "$P2" ] && echo "phase 2" || echo "Task B"; }
log "start: queue $QUEUE"
for item in $QUEUE; do
  run=${item%:*}; k=${item#*:}; R=$H/$run
  if [ "$(xv "[ -s $R/heads/${k}k.done ] && echo yes")" = yes ]; then log "$run ${k}k: done before"; continue; fi
  # 1. the head files in S3, and no head on cf-513v
  log "$run ${k}k: wait for the head final and its optimizer file in S3"
  pat="/heads/${run}(_r[0-9]+)?_${k}k_resblock(_r[0-9]+)?_final"
  until grep -q -E "${pat}\.pth$" "$CF/$run/s3_box_record.tsv" 2> /dev/null && grep -q -E "${pat}_optimizer\.pth$" "$CF/$run/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
  head=$(grep -o -E "${run}(_r[0-9]+)?_${k}k_resblock(_r[0-9]+)?_final\.pth$" "$CF/$run/s3_box_record.tsv" | tail -n 1)
  save=${head%_resblock*}
  log "$run ${k}k: the head files of $save are in S3"
  while [ "$(xv "pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true")" != 0 ]; do sleep 60; done
  # 4 (first). the run folder of Task B on cf-513v
  if [ "$(xv "[ -e $R/run.env ] && echo yes")" != yes ]; then
    timeout 600 rsync -a -e "ssh -p $VP $O" "$CF/box_train/$run/" "$V:$R/" < /dev/null || fail "rsync of the run folder of $run"
    a=$(cd "$CF/box_train/$run" && bash -c "$SUMS"); b=$(xv "cd $R && $SUMS")
    [ -n "$b" ] && [ "$a" = "$b" ] || fail "$R on $LABEL: md5 MISMATCH $a $b"
    log "$R on $LABEL: md5 match $a"
  fi
  got=$(xv "cd $R && source run.env && source score.env && echo \"\$SCORE_CODE|\$CONTEXTS|\$DECODES|\$GIFT_EVAL|\$SCORE_THREADS\"")
  [ "$got" = "$H/code_3c5e53e4|full 8192 1024|b4|/workspace/gift-eval-data|4" ] || fail "the score lines of $run on $LABEL: $got"
  # 2. the save pair and the head final from S3
  timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$run" "$V" "$VP" "$k" 2>&1 | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) scores_v: /"
  timeout 3600 "$PY" "$W/seed_head_to_box.py" "$run" "$V" "$VP" "$save" 2>&1 | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) scores_v: /"
  T=300 xv "[ -s $R/checkpoints/$save.pth ] && [ -s $R/heads/checkpoints/$head ]" || fail "$run ${k}k: no $save.pth or no $head on $LABEL"
  # 3. the done file
  xv "printf 'save %s\nhead %s\n' $R/checkpoints/$save.pth $R/heads/checkpoints/$head > $R/heads/${k}k.tmp && mv $R/heads/${k}k.tmp $R/heads/${k}k.done" \
    || fail "$run ${k}k: no done file"
  # 4. the score loop of the run
  xv "cd $R && mkdir -p logs && { for p in \$(pgrep -f '^bash score_loop[.]sh'); do readlink /proc/\$p/cwd; done | grep -q -x $R || (setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); }" \
    || fail "$run ${k}k: no score loop"
  # 5. the puller of the scores
  (cd "$W" && BOX=$V PORT=$VP RUN=$run LABEL=$LABEL SHA=3c5e53e4 LABELS="b4 b4_c8192 b4_c1024" SLEEP=300 \
    setsid -f nohup bash pull_head_v3.sh "$k" >> "$L/pull_scores_${run}_${k}k_$LABEL.log" 2>&1 < /dev/null)
  ev "SCORES QUEUED $(short "$run") ${k}k on $LABEL ($save)"
done
log "end: the queue is done"
