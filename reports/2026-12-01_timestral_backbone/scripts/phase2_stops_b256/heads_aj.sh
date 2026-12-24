#!/bin/bash
# cf#513, 2026-12-16, run_phase2_stops_brief.md: the head dispatcher of GPU 1 of cf-513aj (the trainer of Task B uses
# GPU 0). The queue: the phase-2 heads 10k, 20k, 40k and 60k back to back, then the head of each stop of Task B when its save
# pair is in S3. The order of the orchestrator of 09:57 UTC: GPU 1 also runs the scores of these stops (cf-513v ends after
# the phase-2 10k head and its 3 scores): the score loops of the 2 runs on cf-513aj, with CUDA_VISIBLE_DEVICES=1 (one
# score at one time on the box; a score can run beside a head: 96 GB). The phase-2 10k head moved here from cf-513v
# (0.47 steps/s from the Hub there; the order of the orchestrator of about 10:04 UTC). Each head: the recipe of the 80k stop (train_head.py of code_3c5e53e4 through follow_heads.sh,
# --covariates --data-root /workspace/gift --schedule linear --steps 15000, resblock, the default seed, 256 rows of
# 32,768 values), alone on GPU 1. In order, for each stop:
#   1. phase 2: the pair from S3 (seed_save_to_head_box.py: each file through .part, md5 = ETag); Task B: wait for the
#      pair in S3 (the record of the trainer puller), then the md5 of the box save = its S3 ETag;
#   2. no other head on the box; head_sampler.sh (GPU 1), then follow_heads.sh with STOPS=<k> and CUDA_VISIBLE_DEVICES=1;
#   3. the head log must say "256 windows of 32768 values", and the head process must have CUDA_VISIBLE_DEVICES=1;
#   4. pull_head_v3.sh <k> (the head final and its optimizer file to S3, the 3 scores to elisa with the 97-row check);
#   5. at 600 rows of the head CSV: the rate near step 300 and the peak memory (head_rate.py), an event line;
#   6. wait for heads/<k>k.done (an event line), then the next stop.
# Before the first stop: READY_cf-513aj (ready_aj.sh), and the phase-2 run folder on the box with the head lines of the
# local copy (HEAD_FLAGS with --data-root /workspace/gift, HEAD_LOOKAHEAD empty; the old and the new lines in this log).
# The events go to logs/events.log (the runner sends them to the orchestrator). A failure prints ABORT and ends.
#   [QUEUE="<run>:<k> ..."] setsid -f nohup bash heads_aj.sh >> logs/heads_aj.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; B=timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k
AJ=root@154.7.90.1; AJP=41198; LABEL=cf-513aj
QUEUE="${QUEUE:-$P2:10 $P2:20 $P2:40 $P2:60 $B:10 $B:20 $B:40 $B:60 $B:80}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$AJP" "$AJ" "$@"; }
log() { echo "$(date -u +%FT%TZ) heads_aj: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "heads_aj ABORT: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
short() { [ "$1" = "$P2" ] && echo "phase 2" || echo "Task B"; }
log "start: queue $QUEUE"
until [ -s "$L/READY_$LABEL" ]; do sleep 60; done
log "$(cat "$L/READY_$LABEL")"
# the phase-2 run folder on the box (heads only)
if [ "$(xa "[ -e $H/$P2/run.env ] && echo yes")" != yes ]; then
  timeout 600 rsync -a -e "ssh -p $AJP $O" "$CF/box_train/$P2/" "$AJ:$H/$P2/" < /dev/null || fail "rsync of the phase-2 run folder"
  a=$(cd "$CF/box_train/$P2" && bash -c "$SUMS"); b=$(xa "cd $H/$P2 && $SUMS")
  [ -n "$b" ] && [ "$a" = "$b" ] || fail "$H/$P2 on $LABEL: md5 MISMATCH $a $b"
  log "$H/$P2 on $LABEL: md5 match $a"
  log "phase-2 run.env before: $(xa "grep -E '^HEAD_(FLAGS|LOOKAHEAD|CODE)=' $H/$P2/run.env | paste -sd' '")"
  xa "cd $H/$P2 && cp -p run.env run.env.before_local && sed -i -e 's#^HEAD_FLAGS=.*#HEAD_FLAGS=\"--covariates --data-root /workspace/gift --schedule linear --steps 15000\"#' -e 's#^HEAD_LOOKAHEAD=.*#HEAD_LOOKAHEAD=#' run.env" \
    || fail "the edit of the phase-2 run.env"
fi
for run in $P2 $B; do
  got=$(xa "cd $H/$run && source run.env && echo \"\$HEAD_FLAGS|\$HEAD_LOOKAHEAD|\$HEAD_CODE|\$MAX_HEADS|\$HEAD_THREADS\"")
  log "$run run.env on $LABEL: $got"
  [ "$got" = "--covariates --data-root /workspace/gift --schedule linear --steps 15000||$H/code_3c5e53e4|1|3" ] || fail "the head lines of $run on $LABEL: $got"
done
scp -q -P "$AJP" $O "$W/head_sampler.sh" "$AJ:$H/head_sampler.sh" || fail "no copy of head_sampler.sh"
# the score loops of the 2 runs on GPU 1 (each reads heads/<k>k.done of its folder; STOPS of run.env)
for run in $P2 $B; do
  got=$(xa "cd $H/$run && source run.env && source score.env && echo \"\$SCORE_CODE|\$CONTEXTS|\$DECODES|\$GIFT_EVAL|\$SCORE_THREADS\"")
  [ "$got" = "$H/code_3c5e53e4|full 8192 1024|b4|/workspace/gift-eval-data|4" ] || fail "the score lines of $run on $LABEL: $got"
  xa "cd $H/$run && mkdir -p logs && { for p in \$(pgrep -f '^bash score_loop[.]sh'); do readlink /proc/\$p/cwd; done | grep -q -x $H/$run || (CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); }" \
    || fail "no score loop of $run"
  log "$run: the score loop runs on $LABEL (GPU 1): $(xa "tail -n 1 $H/$run/logs/score_loop.log")"
done
for item in $QUEUE; do
  run=${item%:*}; k=${item#*:}; R=$H/$run
  if [ "$(xa "[ -s $R/heads/${k}k.done ] && echo yes")" = yes ]; then log "$run ${k}k: done before"; continue; fi
  # 1. the save pair
  if [ "$run" = "$P2" ]; then
    timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$run" "$AJ" "$AJP" "$k" 2>&1 | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) heads_aj: /"
  else
    log "$run ${k}k: wait for the pair in S3"
    until grep -q -E "/ckpt/${run}(_r[0-9]+)?_${k}k_optimizer\.pth$" "$CF/$run/s3_box_record.tsv" 2> /dev/null \
          && grep -q -E "/ckpt/${run}(_r[0-9]+)?_${k}k\.pth$" "$CF/$run/s3_box_record.tsv" 2> /dev/null; do sleep 60; done
  fi
  save=$(xa "ls $R/checkpoints/ | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  [ -n "$save" ] || fail "$run ${k}k: no whole save on $LABEL"
  m=$(T=300 xa "md5sum $R/checkpoints/$save.pth" | cut -c1-32)
  e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$run/ckpt/$save.pth")
  [ -n "$m" ] && [ "$m" = "$e" ] || fail "$run ${k}k: the md5 of $save.pth on $LABEL '$m', its S3 ETag '$e'"
  log "$run ${k}k: $save.pth on $LABEL: md5 $m = its S3 ETag"
  # 2. the head alone on GPU 1
  while [ "$(xa "pgrep -c -f 'python3 .*/[t]rain_head[.]py ' || true")" != 0 ]; do sleep 30; done
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  xa "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final 1 >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (STOPS=$k CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) \
    && sleep 30 && tail -n 2 logs/follow_heads.log" | sed "s/^/$(date -u +%FT%TZ) heads_aj: on $LABEL: /"
  # 3. the head log and the GPU of the head
  seen=""; for i in $(seq 1 40); do
    seen=$(xa "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_${k}k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
  done
  [ "${seen#* steps of }" = "256 windows of 32768 values" ] || fail "$run ${k}k: the head log says '${seen:-nothing in 10 min}', not '256 windows of 32768 values'"
  gpu=$(xa "p=\$(pgrep -f 'train_head[.]py --backbone $R/checkpoints/$save.pth ' | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep -E '^CUDA_VISIBLE_DEVICES='")
  [ "$gpu" = "CUDA_VISIBLE_DEVICES=1" ] || fail "$run ${k}k: the head process has '$gpu'"
  log "$run ${k}k: the head trains: $seen ($save, $gpu)"
  # 4. the puller of the head
  (cd "$W" && BOX=$AJ PORT=$AJP RUN=$run LABEL=$LABEL SHA=3c5e53e4 LABELS="b4 b4_c8192 b4_c1024" SLEEP=300 \
    setsid -f nohup bash pull_head_v3.sh "$k" >> "$L/pull_head_${run}_${k}k_$LABEL.log" 2>&1 < /dev/null)
  # 5. the rate near step 300 and the peak memory
  until [ "$(xa "tail -n 1 $R/logs/head${k}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do sleep 30; done
  mkdir -p "$L/head_${run}_${k}k"
  scp -q -P "$AJP" $O "$AJ:$R/logs/head${k}_rows.tsv" "$AJ:$R/logs/head${k}_gpu.csv" "$L/head_${run}_${k}k/" || fail "no copy of the samples"
  rate=$(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')
  ev "HEAD START $(short "$run") ${k}k on $LABEL GPU 1: $seen; $rate"
  # 6. the end of the head
  until [ "$(xa "[ -s $R/heads/${k}k.done ] && echo yes")" = yes ]; do
    xa "grep -q '${k}k: HEAD FAILED' $R/logs/follow_heads.log" && fail "$run ${k}k: HEAD FAILED after 3 tries"
    sleep 60
  done
  ev "HEAD END $(short "$run") ${k}k on $LABEL: $(xa "grep -E '^\[ *15000\]' $R/logs/head_${k}k.log | tail -n 1 | cut -c1-100")"
done
log "end: the queue is done"
