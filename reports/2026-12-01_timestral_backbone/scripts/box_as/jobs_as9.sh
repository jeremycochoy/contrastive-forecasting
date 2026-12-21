#!/bin/bash
# cf#513, 2026-12-21: v9 for cf-513as: the shared head queue of the 4 boxes (the order of the user of 20:0x UTC, head_claims/README.md):
#   - the claims: $CF/head_claims/<run>_<k>k (mkdir, then owner.txt "<box> <GPU> <UTC time>"), shared by cf-513ar, cf-513as,
#     cf-513at and cf-513au. A stop that another box holds leaves the queue;
#   - each run of the order in RUNS (GPU "x": no trainer on this box). Before the first head of such a run, the run folder of
#     elisa ($CF/box_train/<run>, else $CF/elisa_train/<run>) goes to the box (follow_heads.sh, score_one.sh, head_lookahead.py,
#     run.env, score.env), and the code folders of run.env and score.env must be on the box. SEED=1: the save pair comes from
#     S3 (seed_save_to_head_box.py, each ETag checked) when it is not on the box;
#   - a free GPU first takes a score of a head that is done on this box (the stop ends before a new head starts), then the
#     heads of PRIORITY (the order of the README), then the heads of QUEUE.
# The text of jobs_as.sh (v8):
# cf#513, 2026-12-21: v8 for cf-513as (2x RTX 5090, run_box_as_sphere_brief.md): jobs_ar.sh of box_ar with the folder runner/box_as,
# the default box cf-513as, GPUS="0 1", the short names [E] and [E+Lrep] (the code names of the user). Each GPU takes heads and scores when its
# trainer ends (no head beside a trainer: a head takes about 16 GB and a trainer about 22 GB, more than 31 GB together). The
# brief: "When the trainers end: the 2 heads of 80k first, then the other stops" (PRIORITY="head:<run 0>:80 head:<run 1>:80").
# The text of jobs_ar.sh:
# cf#513, 2026-12-21: v7 for cf-513ar (4x RTX 5090, run_box_ar_brief.md): jobs_aq.sh of w32k_fb32 with the folder runner/box_ar,
# the default box cf-513ar, GPUS="0 1 2 3", the short names C+L_rep, blue and orange. [C] + L_rep has no trainer on the box (its
# GPU "x" in RUNS; copy_saves_rep1c.sh puts its saves on the box and writes its s3_box_record.tsv). No wait for the 80k pair after
# the end of a trainer (the v6 rule): the order of the user "No GPU idles"; the GPU of a trainer takes the next job at once.
# The text of jobs_aq.sh:
# cf#513, 2026-12-17: jobs_am.sh of w32k_ramp for cf-513an (2x RTX 5090, run_w32k_p16_brief.md and run_w32k_w256_brief.md;
# GPUS="0 1"). v3 (11:5x UTC, the head box cf-513ao): BOX, PORT and LABEL from the environment (default cf-513an); a head
# takes a claim first (mkdir of logs/claims/head_<run>_<k>k, shared by the dispatchers of the 2 boxes): a head that another
# box claimed leaves the queue, and its scores count as "other"; SEED=1 (a head box): a save that is not on the box comes
# from S3 first (seed_save_to_head_box.py, each ETag checked). A trainer GPU "x" in RUNS: no trainer on this box.
# v6 (2026-12-18, cf-513aq, run_w32k_p32fb_brief.md): the folder w32k_fb32, the default box cf-513aq, the short name fb32; after
# the end of a trainer, its GPU waits up to 15 min for the 80k pair in S3 (available()), so the 80k head goes first.
# v5 (20:2x UTC, R32): the short name R32. A copy: the dispatchers of v4 run jobs_an.sh, never edit a running script.
# v4 (17:1x UTC, run C): AFTER="<run>:<k>=<run>:<k> ...": a head of the queue starts only when the head after "=" has its
# claim (the order of the orchestrator: when the trainer of C ends, the 80k head first, then the 60k head).
# v2 (10:2x UTC, run B): the score code of each run from its score.env (run A 8090b8a0, run B e2c14843), with
# SCORES_GO as the go of all scores; the event HEAD OOM at the first "out of memory" of a head log (run_w32k_w256_brief.md: "if
# the first head of run B runs out of memory, tell me at once"). The text of jobs_am.sh: the dispatcher of the heads and the scores of the runs of cf-513am (4x RTX 5090), run_w32k_ramp_brief.md
# and the orders of the orchestrator of about 18:45 UTC (3 trainers and 1 head GPU while they train, then all 4 GPUs for
# heads and scores). One job at one time on a GPU (a head beside a trainer cut the trainer to 48 % of its speed, cf-513aj).
# RUNS: "<run>:<trainer GPU>:<window>:<score labels, comma-separated>" for each run. The workers: a GPU with no trainer
# from logs/READY_cf-513am (the local copy checked); the GPU of a trainer after the end of that trainer (supervise.log:
# "stop file, end", an EMERGENCY save, or all starts used).
# A free GPU takes, in this order: (1) a score of a stop whose head is done (the oldest stop first, the runs in the order
# of RUNS, the labels in their order), so the scores of a head follow on the GPU that is free first; (2) the first head
# of QUEUE whose save pair is in S3 (the record of the elisa puller of the trainer).
# A head: the md5 of the box save = its S3 ETag; head_sampler.sh; follow_heads.sh with STOPS=<k> (train_head.py of
# HEAD_CODE: run.env); the line "256 windows of <window> values"; pull_head_v4.sh <k> (the head final and its optimizer
# file to S3, the scores to elisa with the 97-row check, then the event STOP COMPLETE); at 600 rows of the head CSV the
# rate near step 300 and the peak memory (the event HEAD START). A score: score_one.sh <k> <label> of the run folder.
# The scores (the order of the orchestrator of about 19:43 UTC): only with the score code of its next commit. The file
# logs/SCORES_GO holds the sha8 of that code (score.env of each run folder names it): no file, no score. At a head start,
# pull_head_v4.sh with no score label copies the head final and its optimizer file to S3 (the event HEAD IN S3). When the
# head is done and SCORES_GO exists, a second pull_head_v4.sh waits for the scores (the event STOP COMPLETE).
# RESCORE (the order of the orchestrator of about 21:23 UTC): "<run>:<k>:<labels, comma-separated>" of score-only jobs (the
# 80k stops of the 2 8k EMA-ramp runs with score.py of 8090b8a0), whose heads are done on the box: the lowest priority, so a
# GPU takes one only when no score and no head of RUNS is ready. Their puller of the scores starts with their first score.
# EXTRA (the order of the orchestrator of about 22:00 UTC): "<run>:<k>:<label>" of single scores of a done head, each with
# its own puller (for example ours_c8192: --decode ours at the context 8,192).
# PRIORITY (the orders of the orchestrator of about 22:12-22:15 UTC): "score:<run>:<k>:<label>" or "head:<run>:<k>" in the
# order to run first. A free GPU takes the first item whose head is done (a score) or whose save pair is in S3 (a head);
# the other items wait. After them, the order above. An extra label (not a label of RUNS or RESCORE) gets its own puller.
# A new start reads the state of the box (the heads with <k>k.done, the scores with an end file "ok"); BUSY_INIT gives
# the jobs that run at the start ("<gpu>=head:<run>:<k>" or "<gpu>=score:<run>:<k>:<label>"). The file logs/HOLD_jobs
# stops new jobs.
#   RUNS="..." [RESCORE="..."] [EXTRA="..."] [PRIORITY="..."] [QUEUE="<run>:<k> ..."] [BUSY_INIT=...] \
#     setsid -f nohup bash jobs_an.sh >> logs/jobs_an.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=${BOX:-root@71.185.123.229}; P=${PORT:-40696}; LABEL=${LABEL:-cf-513as}; GPUS="${GPUS:-0 1}"; C=${CLAIMS:-$CF/head_claims}   # v9: the shared claims
SEEDER=$CF/runner/seed_save_to_head_box.py
STOPS="${JOB_STOPS:-10 20 40 60 80}"   # v8: JOB_STOPS=80 (the head split of 14:2x UTC: the head box cf-513at does 10k to 60k)
declare -A TG=() WIN=() LABS=() SHORT=() BUSY=() ENDED=() HEADDONE=() SCORED=() PULLED=()
declare -A SSHA=() OOM=()
score_sha() {  # with no argument: the go of the scores (SCORES_GO); with a run: the sha8 of SCORE_CODE of its score.env
  [ -s "$L/SCORES_GO" ] || return 0
  if [ -n "${1:-}" ] && [ -n "${SSHA[$1]:-}" ]; then echo "${SSHA[$1]}"; else head -n 1 "$L/SCORES_GO"; fi
}
NAMES=()
for spec in ${RUNS:?}; do
  IFS=: read -r run g w labs <<< "$spec"
  NAMES+=("$run"); TG[$run]=$g; WIN[$run]=$w; LABS[$run]=${labs//,/ }
  c=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"' _ "$CF/box_train/$run/score.env"); c=${c##*/code_}; SSHA[$run]=${c:0:8}
  case $run in *w32768_d64h4_l3*sphere*) SHORT[$run]="[S64]";; *w32768_d128h8_l3*sphere*) SHORT[$run]="[S128]";; *tau25_cw20_matched_norep_cov_sphere*) SHORT[$run]="orange+sphere";; *tau25_cw20_cov_sphere*) SHORT[$run]="blue+sphere";; *d256h8_align_cov_rep0_sphere_p16*) SHORT[$run]="[E]";; *align_cov_rep1c_sphere_p16*) SHORT[$run]="[E+Lrep]";; *tau25_cw20_matched_norep_cov_p16*) SHORT[$run]="orange";; *tau25_cw20_cov_p16*) SHORT[$run]="blue";; *d256h8_align_cov_rep1c_p16*fb64*) SHORT[$run]="C+L_rep";; *w32768_d256h8*p32*fb32*) SHORT[$run]="fb32";; *w32768_d192h8_l8*fb64*) SHORT[$run]="R32";; *w32768_d256h8*p16*fb64*) SHORT[$run]="w32k C";; *w32768*rep0_p16*) SHORT[$run]="w32k p16";; *w32768_d256h8*) SHORT[$run]="w32k w256";; *l8_*) SHORT[$run]="l8 rep1c";; *rep0*) SHORT[$run]=rep0;; *rep1c*) SHORT[$run]=rep1c;; *) SHORT[$run]=$run;; esac
done
declare -A RLABS=() KNOWN=()
RNAMES=()
for run in "${NAMES[@]}"; do KNOWN[$run]=1; done
for spec in ${RESCORE:-}; do
  IFS=: read -r run k labs <<< "$spec"
  RNAMES+=("$run:$k"); RLABS[$run:$k]=${labs//,/ }; KNOWN[$run]=1
  case $run in *rep0*) SHORT[$run]="8k rep0";; *rep1c*) SHORT[$run]="8k rep1c";; *) SHORT[$run]=$run;; esac
done
XNAMES=(${EXTRA:-})
PRIO=(${PRIORITY:-})
for j in "${PRIO[@]}"; do   # a score of PRIORITY with a label of no list: an extra score
  IFS=: read -r kind run k c <<< "$j"
  [ "$kind" = score ] || continue
  case " ${LABS[$run]:-} ${RLABS[$run:$k]:-} " in *" $c "*) ;; *) XNAMES+=("$run:$k:$c");; esac
done
if [ -n "${QUEUE:-}" ]; then QUEUE=($QUEUE); else
  QUEUE=(); for k in $STOPS; do for run in "${NAMES[@]}"; do QUEUE+=("$run:$k"); done; done
fi
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) jobs_as9 ($LABEL): $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
for x in ${BUSY_INIT:-}; do BUSY[${x%%=*}]=${x#*=}; done
declare -A AFTER_OF=()
for x in ${AFTER:-}; do AFTER_OF[${x%%=*}]=${x#*=}; done
trainer_ended() {  # 0 when the supervise.sh of run $1 has ended
  [ -n "${ENDED[$1]:-}" ] && return 0
  [ "$(xb "grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $H/$1/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null && ENDED[$1]=1
}
declare -A ENDED_AT=()
available() {  # 0 when GPU $1 may take a job
  local run
  [ -s "$L/READY_$LABEL" ] || return 1
  [ -e "$L/HOLD_jobs" ] && return 1
  for run in "${NAMES[@]}"; do   # each run whose trainer uses this GPU must have ended (GPU 0: run 1, then the patch-16 run)
    [ "${TG[$run]}" = "$1" ] || continue
    trainer_ended "$run" || return 1
    # v7 (cf-513ar): no wait for the 80k pair after the end of the trainer (the v6 rule of cf-513aq): no GPU idles.
  done
  return 0
}
in_s3() {  # 0 when the save pair of run $1 at $2k is in S3
  grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k_optimizer\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null \
    && grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null
}
claim() {  # run k gpu: 0 when this box holds the claim of the stop (new or its own), 1 when another box holds it (v9)
  local d="$C/${1}_${2}k" i
  NEWCLAIM=0
  if mkdir "$d" 2> /dev/null; then echo "$LABEL ${3:-?} $(date -u +%FT%TZ)" > "$d/owner.txt"; NEWCLAIM=1; return 0; fi
  for i in 1 2 3; do [ -s "$d/owner.txt" ] && break; sleep 2; done   # the owner writes owner.txt right after its mkdir
  [ "$(cut -d' ' -f1 "$d/owner.txt" 2> /dev/null)" = "$LABEL" ]
}
release() {  # run k: a head that did not start. Only a claim of this call goes (NEWCLAIM=1): an older claim of this box stays
  [ "${NEWCLAIM:-0}" = 1 ] || return 0
  rm -f "$C/${1}_${2}k/owner.txt"; rmdir "$C/${1}_${2}k" 2> /dev/null
}
owner() { cut -d' ' -f1 "$C/${1}_${2}k/owner.txt" 2> /dev/null; }
done_elsewhere() {  # run k: 0 when elisa holds the head or a score of the stop (a box did it before the shared claims, v9)
  local run=$1 k=$2 sha c
  [ -s "$CF/$run/heads/${k}k.done" ] && return 0
  ls "$CF/$run"/heads/checkpoints/*_${k}k_resblock*_final.pth > /dev/null 2>&1 && return 0
  sha=$(score_sha "$run")
  for c in ${LABS[$run]}; do [ -s "$CF/$run/eval/${k}k/${c}_${sha:-none}/gift_eval_results/summary.txt" ] && return 0; done
  return 1
}
drop() {  # run k: the stop leaves the queue of this box (done elsewhere), its scores count as "other"
  local q=() x c
  for x in "${QUEUE[@]}"; do [ "$x" = "$1:$2" ] || q+=("$x"); done; QUEUE=("${q[@]}")
  for c in ${LABS[$1]}; do SCORED[$1:$2:$c]=other; done
  log "${SHORT[$1]} ${2}k: elisa holds its head or a score: not on this box"
}
other_box() {  # run k: another box holds the head: it leaves the queue and its scores count as "other"
  local q=() x c
  for x in "${QUEUE[@]}"; do [ "$x" = "$1:$2" ] || q+=("$x"); done; QUEUE=("${q[@]}")
  for c in ${LABS[$1]}; do SCORED[$1:$2:$c]=other; done
  log "${SHORT[$1]} ${2}k: the stop is on $(owner "$1" "$2"): not on this box"
}
start_score() {  # gpu run k label
  local g=$1 run=$2 k=$3 c=$4
  xb "cd $H/$run && CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_one.sh $k $c >> logs/score_loop.log 2>&1 < /dev/null" || return 1
  BUSY[$g]="score:$run:$k:$c:$(score_sha "$run")"; SCORED[$run:$k:$c]=1
  log "GPU $g: score ${SHORT[$run]} ${k}k $c (score code $(score_sha "$run"))"
  if [ -n "${RLABS[$run:$k]:-}" ] && [ -z "${PULLED[$run:$k:$c]:-}" ]; then   # a re-score: its puller now, one for each label
    (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$(score_sha "$run") LABELS="$c" SLEEP=240 EVENTS=$L/events.log \
      setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_rescore_$c.log" 2>&1 < /dev/null)
    PULLED[$run:$k:$c]=1; log "the puller of the re-score of ${SHORT[$run]} ${k}k $c (score code $(score_sha "$run"))"
  fi
}
ensure_folder() {  # run: the run folder of elisa to the box, once (v9), and the code folders of run.env and score.env on the box
  local run=$1 src c
  xb "[ -s $H/$run/run.env ] && [ -s $H/$run/follow_heads.sh ]" && return 0
  src=$CF/box_train/$run; [ -s "$src/run.env" ] || src=$CF/elisa_train/$run
  [ -s "$src/run.env" ] && [ -s "$src/follow_heads.sh" ] && [ -s "$src/score_one.sh" ] && [ -s "$src/score.env" ] || { log "$run: no run folder on elisa"; return 1; }
  for c in $(bash -c 'source "$1" > /dev/null 2>&1; source "$2" > /dev/null 2>&1; printf "%s %s %s" "$CODE" "${HEAD_CODE:-$CODE}" "$SCORE_CODE"' _ "$src/run.env" "$src/score.env"); do
    xb "[ -s $c/train_head.py ] && [ -s $c/score.py ]" || { log "$run: the code folder $c is not on the box"; return 1; }
  done
  xb "mkdir -p $H/$run/logs $H/$run/heads $H/$run/checkpoints" || return 1
  timeout 300 rsync -a -e "ssh -p $P $O" "$src"/{follow_heads.sh,score_one.sh,head_lookahead.py,run.env,score.env} "$B:$H/$run/" < /dev/null || { log "$run: the copy of the run folder failed"; return 1; }
  xb "sed -i 's/^MAX_HEADS=.*/MAX_HEADS=2/' $H/$run/run.env"   # 2 GPUs: the head follower of the run waits for no head of the other GPU
  log "$run: the run folder of $src on the box (follow_heads.sh, score_one.sh, head_lookahead.py, run.env with MAX_HEADS=2, score.env)"
}
start_head() {  # gpu run k
  local g=$1 run=$2 k=$3 R=$H/$2 save m e csv final
  [ "${TG[$run]}" != x ] || ensure_folder "$run" || return 1
  save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  if [ -z "$save" ] && [ "${SEED:-0}" = 1 ]; then   # a head box: the pair from S3 first
    log "$run ${k}k: the save pair from S3 to the box (seed_save_to_head_box.py)"
    timeout 1800 "$PY" "$SEEDER" "$run" "$B" "$P" "$k" >> "$L/seed_${LABEL}.log" 2>&1 || log "$run ${k}k: the seed failed (seed_${LABEL}.log)"
    save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  fi
  [ -n "$save" ] || { log "$run ${k}k: no whole save on the box: later"; return 1; }
  m=$(T=300 xb "md5sum $R/checkpoints/$save.pth" | cut -c1-32)
  e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$run/ckpt/$save.pth")
  [ -n "$m" ] && [ "$m" = "$e" ] || { log "$run ${k}k: the md5 of $save.pth on the box '$m', its S3 ETag '$e': later"; return 1; }
  log "$run ${k}k on GPU $g: $save.pth md5 $m = its S3 ETag"
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  xb "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final $g >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (STOPS=$k CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null)" \
    || { log "$run ${k}k: no start on GPU $g"; return 1; }
  BUSY[$g]="head:$run:$k"
  (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=none LABELS=" " SLEEP=240 EVENTS=$L/events.log \
    setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_head.log" 2>&1 < /dev/null)
  ( seen=""; for i in $(seq 1 40); do
      seen=$(xb "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_${k}k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
    done
    [ "${seen#* steps of }" = "256 windows of ${WIN[$run]} values" ] || ev "HEAD PROBLEM ${SHORT[$run]} ${k}k on GPU $g: the head log says '${seen:-nothing in 10 min}'"
    end=$(( $(date +%s) + 3600 ))
    until [ "$(xb "tail -n 1 $R/logs/head${k}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do
      [ "$(date +%s)" -lt "$end" ] || { ev "HEAD PROBLEM ${SHORT[$run]} ${k}k on GPU $g: fewer than 600 rows after 60 min"; exit 0; }; sleep 30; done
    mkdir -p "$L/head_${run}_${k}k"
    scp -q -P "$P" $O "$B:$R/logs/head${k}_rows.tsv" "$B:$R/logs/head${k}_gpu.csv" "$L/head_${run}_${k}k/"
    ev "HEAD START ${SHORT[$run]} ${k}k on $LABEL GPU $g: $seen; $(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')" ) &
  return 0
}
pull_scores() {  # the puller of the scores of each done head, once, when SCORES_GO exists
  local run k sha
  [ -n "$(score_sha)" ] || return 0
  for run in "${NAMES[@]}"; do sha=$(score_sha "$run"); for k in $STOPS; do
    [ -n "${HEADDONE[$run:$k]:-}" ] && [ -z "${PULLED[$run:$k]:-}" ] || continue
    (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$sha LABELS="${LABS[$run]}" SLEEP=240 EVENTS=$L/events.log \
      setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k.log" 2>&1 < /dev/null)
    PULLED[$run:$k]=1; log "the puller of the scores of ${SHORT[$run]} ${k}k (score code $sha)"
  done; done
}
pick() {  # GPU $1 is free: start the first job
  local g=$1 run k c j
  for k in $STOPS; do   # v9: a score of a head that is done on this box first (the stop ends before a new head starts)
    [ -n "$(score_sha)" ] || break
    for run in "${NAMES[@]}"; do
      [ -n "${HEADDONE[$run:$k]:-}" ] || continue
      for c in ${LABS[$run]}; do
        [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
        start_score "$g" "$run" "$k" "$c" && return 0
      done
    done
  done
  for j in "${PRIO[@]}"; do   # the items of PRIORITY first, in their order
    IFS=: read -r kind run k c <<< "$j"
    if [ "$kind" = head ]; then
      local q x; q=""
      for x in "${!QUEUE[@]}"; do [ "${QUEUE[$x]}" = "$run:$k" ] && q=$x; done
      [ -n "$q" ] && in_s3 "$run" "$k" || continue
      if [ "$(owner "$run" "$k")" != "$LABEL" ] && done_elsewhere "$run" "$k"; then drop "$run" "$k"; continue; fi   # v9
      claim "$run" "$k" "$g" || { other_box "$run" "$k"; continue; }   # v9: the shared claims; the next item
      if start_head "$g" "$run" "$k"; then unset "QUEUE[$q]"; QUEUE=("${QUEUE[@]}"); return 0; fi
      release "$run" "$k"
    else
      [ -n "$(score_sha)" ] || continue
      { [ -n "${HEADDONE[$run:$k]:-}" ] || [ -n "${RLABS[$run:$k]:-}" ]; } && [ -z "${SCORED[$run:$k:$c]:-}" ] || continue
      start_score "$g" "$run" "$k" "$c" || continue
      case " ${LABS[$run]:-} ${RLABS[$run:$k]:-} " in
        *" $c "*) ;;
        *) (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$(score_sha "$run") LABELS="$c" SLEEP=240 EVENTS=$L/events.log \
             setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_$c.log" 2>&1 < /dev/null)
           log "the puller of the extra score ${SHORT[$run]} ${k}k $c" ;;
      esac
      return 0
    fi
  done
  if [ -n "$(score_sha)" ]; then   # the extra scores
    for j in "${XNAMES[@]}"; do
      IFS=: read -r run k c <<< "$j"
      [ -n "${HEADDONE[$run:$k]:-}" ] && [ -z "${SCORED[$run:$k:$c]:-}" ] || continue
      if start_score "$g" "$run" "$k" "$c"; then
        (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$(score_sha "$run") LABELS="$c" SLEEP=240 EVENTS=$L/events.log \
          setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_$c.log" 2>&1 < /dev/null)
        log "the puller of the extra score ${SHORT[$run]} ${k}k $c"; return 0
      fi
    done
  fi
  for k in $STOPS; do
    [ -n "$(score_sha)" ] || break
    for run in "${NAMES[@]}"; do
      [ -n "${HEADDONE[$run:$k]:-}" ] || continue
      for c in ${LABS[$run]}; do
        [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
        start_score "$g" "$run" "$k" "$c" && return 0
      done
    done
  done
  for j in "${!QUEUE[@]}"; do
    run=${QUEUE[$j]%:*}; k=${QUEUE[$j]#*:}
    in_s3 "$run" "$k" || continue
    a=${AFTER_OF[$run:$k]:-}; [ -z "$a" ] || [ -d "$C/${a%:*}_${a#*:}k" ] || continue   # v4: AFTER
    if [ "$(owner "$run" "$k")" != "$LABEL" ] && done_elsewhere "$run" "$k"; then drop "$run" "$k"; return 1; fi   # v9
    claim "$run" "$k" "$g" || { other_box "$run" "$k"; return 1; }   # QUEUE changes: the next item in the next round
    if start_head "$g" "$run" "$k"; then unset "QUEUE[$j]"; QUEUE=("${QUEUE[@]}"); return 0; fi
    release "$run" "$k"
  done
  [ -n "$(score_sha)" ] || return 1
  local labs; labs=$(for j in "${RNAMES[@]}"; do echo ${RLABS[$j]}; done | tr ' ' '\n' | awk '!seen[$0]++')
  for c in $labs; do   # the re-scores: the lowest priority, each label over all items (8,192 first, the order of about 04:28 UTC)
    for j in "${RNAMES[@]}"; do
      run=${j%:*}; k=${j#*:}
      case " ${RLABS[$j]} " in *" $c "*) ;; *) continue;; esac
      [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
      start_score "$g" "$run" "$k" "$c" && return 0
    done
  done
  return 1
}
remaining() {  # the count of the scores still to start
  local n=0 run k c
  for run in "${NAMES[@]}"; do for k in $STOPS; do for c in ${LABS[$run]}; do [ -n "${SCORED[$run:$k:$c]:-}" ] || n=$((n + 1)); done; done; done
  for j in "${RNAMES[@]}"; do for c in ${RLABS[$j]}; do [ -n "${SCORED[${j%:*}:${j#*:}:$c]:-}" ] || n=$((n + 1)); done; done
  for j in "${XNAMES[@]}"; do [ -n "${SCORED[$j]:-}" ] || n=$((n + 1)); done
  echo "$n"
}
init_state() {  # a new start: the heads with <k>k.done and the scores with an end file "ok" on the box are done
  local f run k c rest q x y kind globs=""
  local sha s; sha=$(score_sha); sha=${sha:-none}
  for run in "${NAMES[@]}"; do s=$(score_sha "$run"); globs="$globs $run/heads/*k.done $run/eval/*/*_${s:-none}/end"; done
  for j in "${RNAMES[@]}"; do globs="$globs ${j%:*}/eval/*/*_$sha/end"; done
  for run in "${NAMES[@]}"; do for k in $STOPS; do [ -s "$L/pull_head_${run}_${k}k.log" ] && PULLED[$run:$k]=1; done; done
  for j in "${RNAMES[@]}"; do for c in ${RLABS[$j]}; do [ -s "$L/pull_head_${j%:*}_${j#*:}k_rescore_$c.log" ] && PULLED[$j:$c]=1; done; done
  while read -r f rest; do
    run=${f%%/*}; [ -n "${KNOWN[$run]:-}" ] || continue
    case $f in
      */heads/*k.done) k=${f##*/}; k=${k%k.done}; HEADDONE[$run:$k]=1
        q=(); for x in "${QUEUE[@]}"; do [ "$x" = "$run:$k" ] || q+=("$x"); done; QUEUE=("${q[@]}") ;;
      */eval/*/end) s=$(score_sha "$run"); k=${f#*/eval/}; k=${k%%k/*}; c=${f%_${s}/end}; c=${c##*/}; [ "$rest" = ok ] && SCORED[$run:$k:$c]=1 ;;
    esac
  done < <(xb "cd $H && for f in $globs; do [ -s \$f ] && echo \"\$f \$(head -n 1 \$f)\"; done")
  for x in "${BUSY[@]}"; do   # a busy job at the start: a score counts as started, a head leaves the queue
    IFS=: read -r kind run k c _ <<< "$x"
    if [ "$kind" = score ]; then SCORED[$run:$k:$c]=1; else
      q=(); for y in "${QUEUE[@]}"; do [ "$y" = "$run:$k" ] || q+=("$y"); done; QUEUE=("${q[@]}")
    fi
  done
  for x in "${QUEUE[@]}"; do   # the claims of the other box at the start
    [ -s "$C/${x%:*}_${x#*:}k/owner.txt" ] && [ "$(owner "${x%:*}" "${x#*:}")" != "$LABEL" ] && other_box "${x%:*}" "${x#*:}"
  done
  log "state from the box: heads done ${!HEADDONE[*]}; scores done or running ${!SCORED[*]}; score pullers started ${!PULLED[*]}"
}
init_state
log "start: runs ${NAMES[*]}; priority ${PRIO[*]}; extra ${XNAMES[*]}; re-scores ${RNAMES[*]}; score code $(score_sha) (by run: $(for r in "${NAMES[@]}"; do printf "%s " "${SHORT[$r]}=${SSHA[$r]}"; done)); head queue ${QUEUE[*]}; busy at the start: ${BUSY[*]}"
while [ "${#QUEUE[@]}" -gt 0 ] || [ "${#BUSY[@]}" -gt 0 ] || [ "$(remaining)" -gt 0 ]; do
  for g in $GPUS; do
    if [ -n "${BUSY[$g]:-}" ]; then
      IFS=: read -r kind run k c ssha <<< "${BUSY[$g]}"
      if [ "$kind" = head ]; then
        if [ -z "${OOM[$run:$k]:-}" ] && [ "$(xb "grep -c -i 'out of memory' $H/$run/logs/head_${k}k.log 2> /dev/null")" -gt 0 ] 2> /dev/null; then
          OOM[$run:$k]=1; ev "HEAD OOM ${SHORT[$run]} ${k}k on GPU $g: 'out of memory' in head_${k}k.log ($(xb "grep -i -m 1 'out of memory' $H/$run/logs/head_${k}k.log" | cut -c1-160))"
        fi
        if [ "$(xb "[ -s $H/$run/heads/${k}k.done ] && echo yes")" = yes ]; then
          ev "HEAD END ${SHORT[$run]} ${k}k on GPU $g: $(xb "grep -h -E '^\[ *15000\]' $H/$run/logs/head_${k}k.log 2> /dev/null | tail -n 1 | cut -c1-90")"
          HEADDONE[$run:$k]=1; unset "BUSY[$g]"
        elif xb "grep -q '${k}k: HEAD FAILED' $H/$run/logs/follow_heads.log 2> /dev/null"; then
          ev "HEAD FAILED ${SHORT[$run]} ${k}k on GPU $g"; unset "BUSY[$g]"
          for c in ${LABS[$run]}; do SCORED[$run:$k:$c]=failed; done
        fi
      else
        e=$(xb "cat $H/$run/eval/${k}k/${c}_$ssha/end 2> /dev/null")
        if [ -n "$e" ]; then
          [ "$e" = ok ] || ev "SCORE FAILED ${SHORT[$run]} ${k}k $c on GPU $g (3 tries)"
          log "GPU $g: score ${SHORT[$run]} ${k}k $c: $e"; unset "BUSY[$g]"
        fi
      fi
    fi
    [ -z "${BUSY[$g]:-}" ] || continue
    available "$g" || continue
    pick "$g" || true
  done
  pull_scores
  sleep 60
done
log "end: all heads and scores done"
ev "JOBS END $LABEL: all heads and scores of the runs ended"
