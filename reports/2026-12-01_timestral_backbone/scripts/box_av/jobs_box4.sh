#!/bin/bash
# v15 (jobs_box4.sh, 2026-12-23 21:0x UTC, cf-513bj): the short name [C0 seed 3] for the seed 3 run (jobs_box3.sh named it "w32k C"). The rest is jobs_box3.sh.
# cf#513, 2026-12-23: v12 jobs_box.sh, the dispatcher of jobs_av.sh (v11) for the heads and scores on one other box (cf-513bd, and
# later cf-513bb, cf-513bc, cf-513be), with BOX, PORT, LABEL and GPUS from the environment. The changes:
#   - the hold files of one box: logs/HOLD_<LABEL>_gpu<g> and logs/HOLD_jobs_<LABEL> (logs/HOLD_jobs still holds all boxes), so the
#     hold files of cf-513av do not hold the GPUs of the other boxes.
#   - scale_ok: only the width-512 muP runs ([F], [F+Lrep]). [L9] has width 256 (the head size 32 is the base head size: no
#     attention scale) and 9 layers (the branch scale 6/9). check_resume_av.py checked these scales at its resume (PASS).
#   - hc_of: the rows _ab<n> and _abC<n> (the seed band) claim their heads in ablation_claims/.
# v14 (jobs_box3.sh, 2026-12-23 14:4x UTC): HEADS_ONLY=1: only heads, in the order of PRIORITY then QUEUE, no score job and no score puller
# (the scores run on other boxes, score_queue_av.sh).
# v13 (jobs_box2.sh, 2026-12-23 06:3x UTC): [L9] also claims its heads in ablation_claims/ (the RTX 5090 queue claims them there).
#   BOX=root@<ip> PORT=<port> LABEL=cf-513bd GPUS="0" JOB_STOPS="40 80 130" RUNS="..." ... setsid -f nohup bash jobs_box.sh
#     >> logs/jobs_<box>.log 2>&1 < /dev/null
# cf#513, 2026-12-22: v9 for cf-513av (4x RTX PRO 6000 WS, run_box_av_f_brief.md): jobs_as.sh of box_as with the folder runner/box_av,
# the default box cf-513av, GPUS="0 1 2 3", the short names [F] and [F+Lrep]. GPUs 2 and 3 take the heads and the scores from READY;
# the GPU of a trainer takes them when its trainer ends. The brief: "Each stop at once on GPU 2 or 3 when its save exists" (the head,
# then its 3 scores). Two additions:
#   - the check of the brief "a loaded [F] save has the attention scale sqrt(32) / 64 before the first head": before the first head
#     of each run with each head code (HEAD_CODE of run.env on the box), save_scale_check.py on the CPU of the box loads the save
#     with M.load_backbone of the head code. PASS: logs/save_scale_ok_<run>_<sha8> and the event SAVE SCALE CHECK PASS. FAIL: the
#     event SAVE SCALE CHECK FAIL, logs/HOLD_jobs (no new job) and no head;
#   - each claim also goes to the shared folder $CF/head_claims/<run>_<k>k (owner.txt "<box> <GPU> <UTC time>", its README rule 3).
# v10 (12:1x UTC, the third trainer [BN] on GPU 3, the order of about 12:00 UTC: its heads and 3 scores at 10k, 20k, 40k and 80k on
# GPU 2; the [F] heads keep the first place; a head may share a 95 GB GPU with a trainer if the sum of the peaks fits):
#   - ONLY="<run>=<gpu>,<gpu> ...": the GPUs that may take the jobs of a run (no entry: any GPU);
#   - RUN_STOPS="<run>=<k>,<k> ...": the stops of a run (no entry: STOPS); the queue, the scores and remaining() read them;
#   - logs/HOLD_gpu<g>: GPU g takes no new job (for example a head beside a trainer that would not fit).
#   The trainer GPU "x" of [BN] in RUNS lets GPU 3 take jobs beside the [BN] trainer.
# v11 (20:3x UTC, rows 6 and 10 of the L_align ablation on GPU 0 and GPU 1 after the [F] trainers, the order of the orchestrator of
# about 20:25 UTC): the claim of a head of an ablation row (a run name with _ab<row>) goes to the shared ablation queue
# $CF/ablation_claims/<run>_<k>k (owner.txt "<box> <GPU> <UTC time>", run_ablation_brief.md), the other heads to head_claims/.
# The text of jobs_as.sh:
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
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=${BOX:-root@70.78.140.110}; P=${PORT:-37502}; LABEL=${LABEL:-cf-513av}; GPUS="${GPUS:-0 1 2 3}"; C=$L/claims; mkdir -p "$C"
HC=$CF/head_claims
SEEDER=$CF/runner/seed_save_to_head_box.py
STOPS="${JOB_STOPS:-10 20 40 60 80}"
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
  case $run in *_l9_align_cov_rep1c_sphere_mupe*) SHORT[$run]="[L9]";; *_abC0_seed2) SHORT[$run]="[C0 seed 2]";; *_abC0_seed3) SHORT[$run]="[C0 seed 3]";; *d512h8_align_cov_rep0_sphere_mupe*) SHORT[$run]="[F]";; *tau25_cw20_norep_cov_sphere*) SHORT[$run]="[BN]";; *_ab06_gru) SHORT[$run]="[row 6]";; *_ab10_dropout01) SHORT[$run]="[row 10]";; *d512h8_align_cov_rep1c_sphere_mupe*) SHORT[$run]="[F+Lrep]";; *align_cov_rep0_sphere_p16*) SHORT[$run]="[E]";; *align_cov_rep1c_sphere_p16*) SHORT[$run]="[E+Lrep]";; *tau25_cw20_matched_norep_cov_p16*) SHORT[$run]="orange";; *tau25_cw20_cov_p16*) SHORT[$run]="blue";; *d256h8_align_cov_rep1c_p16*fb64*) SHORT[$run]="C+L_rep";; *w32768_d256h8*p32*fb32*) SHORT[$run]="fb32";; *w32768_d192h8_l8*fb64*) SHORT[$run]="R32";; *w32768_d256h8*p16*fb64*) SHORT[$run]="w32k C";; *w32768*rep0_p16*) SHORT[$run]="w32k p16";; *w32768_d256h8*) SHORT[$run]="w32k w256";; *l8_*) SHORT[$run]="l8 rep1c";; *rep0*) SHORT[$run]=rep0;; *rep1c*) SHORT[$run]=rep1c;; *) SHORT[$run]=$run;; esac
done
declare -A ONLY_OF=() RSTOPS=()
for x in ${ONLY:-}; do ONLY_OF[${x%%=*}]=${x#*=}; done
for x in ${RUN_STOPS:-}; do RSTOPS[${x%%=*}]=${x#*=}; done
allowed() {  # run gpu: 0 when GPU $2 may take a job of run $1 (ONLY)
  [ -z "${ONLY_OF[$1]:-}" ] && return 0
  [[ ",${ONLY_OF[$1]}," == *",$2,"* ]]
}
stops_of() {  # run: its stops (RUN_STOPS, else STOPS)
  if [ -n "${RSTOPS[$1]:-}" ]; then tr ',' ' ' <<< "${RSTOPS[$1]}"; else echo $STOPS; fi
}
has_stop() {  # run k: 0 when k is a stop of the run
  [[ " $(stops_of "$1") " == *" $2 "* ]]
}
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
  QUEUE=(); for k in $STOPS; do for run in "${NAMES[@]}"; do has_stop "$run" "$k" && QUEUE+=("$run:$k"); done; done
fi
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) jobs_box ($LABEL): $*"; }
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
  [ -e "$L/HOLD_jobs_$LABEL" ] && return 1
  [ -e "$L/HOLD_${LABEL}_gpu$1" ] && return 1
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
HC0=$HC   # v11: the head_claims folder (claim() and release() have a local HC)
hc_of() {  # run: the shared claim folder of its heads (v11: an ablation row -> ablation_claims)
  case $1 in *_ab[0-9]*|*_abC[0-9]*|*_l9_*) echo "$CF/ablation_claims";; *) echo "$HC0";; esac   # v13: [L9] too (the 5090 queue)
}
claim() {  # run k [gpu]: 0 when this box holds the claim of the head (new or its own), 1 when another box holds it
  local HC; HC=$(hc_of "$1")
  if mkdir "$HC/${1}_${2}k" 2> /dev/null; then echo "$LABEL ${3:-?} $(date -u +%FT%TZ)" > "$HC/${1}_${2}k/owner.txt"
  elif [ "$(cut -d' ' -f1 "$HC/${1}_${2}k/owner.txt" 2> /dev/null)" != "$LABEL" ]; then
    mkdir -p "$C/head_${1}_${2}k" && echo "$(cut -d' ' -f1 "$HC/${1}_${2}k/owner.txt" 2> /dev/null) (the shared claim)" > "$C/head_${1}_${2}k/box"; return 1
  fi
  if mkdir "$C/head_${1}_${2}k" 2> /dev/null; then echo "$LABEL $(date -u +%FT%TZ)" > "$C/head_${1}_${2}k/box"; return 0; fi
  [ "$(cut -d' ' -f1 "$C/head_${1}_${2}k/box" 2> /dev/null)" = "$LABEL" ]
}
release() {  # run k: a head that did not start: its claims go
  local HC; HC=$(hc_of "$1")
  rm -f "$C/head_${1}_${2}k/box"; rmdir "$C/head_${1}_${2}k" 2> /dev/null
  [ "$(cut -d' ' -f1 "$HC/${1}_${2}k/owner.txt" 2> /dev/null)" = "$LABEL" ] && { rm -f "$HC/${1}_${2}k/owner.txt"; rmdir "$HC/${1}_${2}k" 2> /dev/null; }
  return 0
}
scale_ok() {  # run k save gpu: 0 when save_scale_check.py passed for this run and its head code (once for each pair)
  local run=$1 k=$2 save=$3 g=$4 hc hs out
  case $run in *d512h8*_mupe_*) ;; *) return 0 ;; esac   # v12: only the width-512 muP runs ([F], [F+Lrep])
  hc=$(xb "cd $H/$run && source run.env > /dev/null 2>&1 && printf %s \"\${HEAD_CODE:-\$CODE}\""); hs=${hc##*/code_}; hs=${hs:0:8}
  [ -n "$hs" ] || { log "$run ${k}k: no HEAD_CODE in run.env on the box"; return 1; }
  [ -s "$L/save_scale_ok_${run}_$hs" ] && return 0
  scp -q -P "$P" $O "$W/save_scale_check.py" "$B:$H/save_scale_check.py" || return 1
  out=$(T=900 xb "cd $H && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 -W ignore save_scale_check.py $hc $H/$run/checkpoints/$save.pth 2>&1")
  echo "$out" > "$L/save_scale_check_${run}_${k}k_$hs.txt"
  if [ "$(grep -E '^save_scale_check: ' <<< "$out" | tail -n 1)" = "save_scale_check: PASS" ]; then
    echo "$(date -u +%FT%TZ) $save.pth with the head code $hc: PASS" > "$L/save_scale_ok_${run}_$hs"
    ev "SAVE SCALE CHECK PASS ${SHORT[$run]} ${k}k (head code $hs, before its first head on GPU $g): $(grep -E '^the attribute attn_scale' <<< "$out" | cut -c1-120)"
    return 0
  fi
  touch "$L/HOLD_jobs_$LABEL"
  ev "SAVE SCALE CHECK FAIL ${SHORT[$run]} ${k}k (head code $hs): no head, logs/HOLD_jobs_$LABEL written: $(grep -E '^save_scale_check: ' <<< "$out" | tail -n 1 | cut -c1-240)"
  return 1
}
other_box() {  # run k: another box holds the head: it leaves the queue and its scores count as "other"
  local q=() x c
  for x in "${QUEUE[@]}"; do [ "$x" = "$1:$2" ] || q+=("$x"); done; QUEUE=("${q[@]}")
  for c in ${LABS[$1]}; do SCORED[$1:$2:$c]=other; done
  log "${SHORT[$1]} ${2}k: the head is on $(cut -d' ' -f1 "$C/head_${1}_${2}k/box" 2> /dev/null): not on this box"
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
start_head() {  # gpu run k
  local g=$1 run=$2 k=$3 R=$H/$2 save m e csv final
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
  scale_ok "$run" "$k" "$save" "$g" || { log "$run ${k}k: no head (the save scale check)"; return 1; }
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
  [ "${HEADS_ONLY:-0}" = 1 ] && return 0   # v14: the scores of these heads run on other boxes (score_queue_av.sh)
  [ -n "$(score_sha)" ] || return 0
  for run in "${NAMES[@]}"; do sha=$(score_sha "$run"); for k in $(stops_of "$run"); do
    [ -n "${HEADDONE[$run:$k]:-}" ] && [ -z "${PULLED[$run:$k]:-}" ] || continue
    (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=$sha LABELS="${LABS[$run]}" SLEEP=240 EVENTS=$L/events.log \
      setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k.log" 2>&1 < /dev/null)
    PULLED[$run:$k]=1; log "the puller of the scores of ${SHORT[$run]} ${k}k (score code $sha)"
  done; done
}
pick() {  # GPU $1 is free: start the first job
  local g=$1 run k c j
  for j in "${PRIO[@]}"; do   # the items of PRIORITY first, in their order
    IFS=: read -r kind run k c <<< "$j"
    allowed "$run" "$g" || continue
    if [ "$kind" = head ]; then
      local q x; q=""
      for x in "${!QUEUE[@]}"; do [ "${QUEUE[$x]}" = "$run:$k" ] && q=$x; done
      [ -n "$q" ] && in_s3 "$run" "$k" || continue
      claim "$run" "$k" "$g" || { other_box "$run" "$k"; return 1; }   # v3: the claims hold for the items of PRIORITY too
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
  [ "${HEADS_ONLY:-0}" = 1 ] && { for j in "${!QUEUE[@]}"; do run=${QUEUE[$j]%:*}; k=${QUEUE[$j]#*:}; allowed "$run" "$g" || continue; in_s3 "$run" "$k" || continue
      claim "$run" "$k" "$g" || { other_box "$run" "$k"; return 1; }
      if start_head "$g" "$run" "$k"; then unset "QUEUE[$j]"; QUEUE=("${QUEUE[@]}"); return 0; fi; release "$run" "$k"; done; return 1; }
  if [ -n "$(score_sha)" ]; then   # the extra scores
    for j in "${XNAMES[@]}"; do
      IFS=: read -r run k c <<< "$j"
      allowed "$run" "$g" || continue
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
      allowed "$run" "$g" || continue
      [ -n "${HEADDONE[$run:$k]:-}" ] || continue
      for c in ${LABS[$run]}; do
        [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
        start_score "$g" "$run" "$k" "$c" && return 0
      done
    done
  done
  for j in "${!QUEUE[@]}"; do
    run=${QUEUE[$j]%:*}; k=${QUEUE[$j]#*:}
    allowed "$run" "$g" || continue
    in_s3 "$run" "$k" || continue
    a=${AFTER_OF[$run:$k]:-}; [ -z "$a" ] || [ -d "$C/head_${a%:*}_${a#*:}k" ] || continue   # v4: AFTER
    claim "$run" "$k" "$g" || { other_box "$run" "$k"; return 1; }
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
  [ "${HEADS_ONLY:-0}" = 1 ] && { echo 0; return; }
  for run in "${NAMES[@]}"; do for k in $(stops_of "$run"); do for c in ${LABS[$run]}; do [ -n "${SCORED[$run:$k:$c]:-}" ] || n=$((n + 1)); done; done; done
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
    [ -s "$C/head_${x%:*}_${x#*:}k/box" ] && [ "$(cut -d' ' -f1 "$C/head_${x%:*}_${x#*:}k/box")" != "$LABEL" ] && other_box "${x%:*}" "${x#*:}"
    y=$(hc_of "${x%:*}")
    [ -s "$y/${x%:*}_${x#*:}k/owner.txt" ] && [ "$(cut -d' ' -f1 "$y/${x%:*}_${x#*:}k/owner.txt")" != "$LABEL" ] && other_box "${x%:*}" "${x#*:}"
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
