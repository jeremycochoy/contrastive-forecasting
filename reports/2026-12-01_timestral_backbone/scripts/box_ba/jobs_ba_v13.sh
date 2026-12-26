#!/bin/bash
# cf#513, 2026-12-23: jobs_ba_v12.sh = jobs_ba_v11.sh (jobs_ax_v11.sh of box_ax for cf-513ba, SPECIALS empty) with the fill rule of the
# drain (the orchestrator, 03:1x UTC: "a free GPU of a draining box still claims an open job when that job will end (head and its
# scores) before the last running job of the box"). In the drain, a head job (steps 2 and 4) is claimed only when now + its length
# <= the end of the last running job of the box. The length: a 15k head and its 3 scores 9,000 s, a small blue head ([SC64],
# [SC128b]) 3,600 s, an L9 head 18,000 s (not measured). The end of a running head: now + the ETA of its log + FILL_SCORES (2,400 s,
# its scores); a running score: now + 1,800 s. No running job: no claim (then the event NO JOB). No new trainer in the drain.
# v13 (04:2x UTC) = v12 + the changes of jobs_ax_v12.sh (the end of the 5090 queue, the orchestrator, 04:10 UTC): SKIP_JOBS (default
# "10:80 C0:80": the 80k heads of row 10 and of C0 run on their own boxes; no claim folder for them) leave every step and open_count;
# the event NO JOB after 2 min with no job on any GPU.
# cf#513, 2026-12-22 (run_ablation_brief.md, "The jobs: one shared queue for all boxes"): the dispatcher of the 8 GPUs of cf-513ba.
# The queue: /home/jupyter/cf_runs/cf-513/ablation_claims/. A claim: mkdir ablation_claims/<run> (a trainer) or
# ablation_claims/<run>_<k>k (a head and its 3 scores), then "<box> <GPU> <UTC time>" in owner.txt. A failed mkdir: the next job.
# A free GPU (READY_cf-513ba, SMOKE_DONE, no logs/HOLD_jobs, no logs/HOLD_gpu<g>) takes, in this order:
#   1. a score of a head of this box that is done (the claim of a head holds its 3 scores: ts, ts_c8192, ts_c1024);
#   2. the head of a save pair that exists in S3 (the puller record $CF/<run>/s3_box_record.tsv), lowest step first, then the order of
#      the tables (rows_ba.tsv); the stops 10 20 40 80 (the brief);
#   3. a trainer: the first row of rows_ba.tsv with no claim whose smoke test passed on this box (SMOKE_DONE): make_run_ba.sh <row> <GPU>
#      (box_train/<run>, then the run.env must equal the staged run.env but for the GPU line), then start_ba.sh <run> <GPU>, the watch
#      of the stop rule (watch_ba.sh, RUNS=<run>) and the fast copy of the end pair to S3 (end_copy_ba.sh <run>).
# The parts of jobs_ar_v11.sh of box_ar: start_head (the md5 of the box save = its S3 ETag; the pair from S3 first when it is not on the
# box: seed_save_to_head_box.py; head_sampler.sh; follow_heads.sh with STOPS=<k>; the check "256 windows of 32768 values"; the event
# HEAD START at 600 rows), start_score (score_one.sh <k> <label>), the pullers pull_head_v4.sh (the head final and its optimizer file to
# S3; then the 3 scores to elisa with the 98-line check, and the event STOP COMPLETE). A head of a run with no run folder on the box gets
# the staged run folder of make_run_ba.sh (the head reads HEAD_CODE and HEAD_FLAGS of run.env, and the args of the save).
# A trainer GPU is free again when supervise.sh of its run ends ("stop file, end", "EMERGENCY save", "starts used, end"). A start that
# aborts with no supervise.sh of the run on the box writes logs/HOLD_gpu<g> (the runner looks first). The file logs/HOLD_jobs stops
# new jobs. A new start reads the state of the box and the claims of this box (BUSY_INIT="<gpu>=trainer:<run> <gpu>=head:<run>:<k>
# <gpu>=score:<run>:<k>:<label> ..."). When no GPU has a job for 10 min: the event NO JOB (once each hour at most).
# v3 (13:5x UTC, a copy: never edit the script of a running dispatcher): the extra head jobs of extra_heads_ba.tsv (the orchestrator:
# the heads of 20k, 40k and 80k of [BN], trained on cf-513av) join the heads of step 2, each run with its own stops (stops_of). The
# run folder of an extra run on the box: its elisa run folder box_train/<run> with MAX_HEADS=8 (the heads only).
# v4 (18:4x UTC, a copy): the low-priority head jobs of extra_heads_ba.tsv (column 6 "low": [SC64] and [SC128b], the orchestrator: "the
# LAST jobs, after all the heads of the ablation rows and of [BN] [...] only when no other job is open") form step 4, after the
# trainers. The loops visit the stops 10 20 40 60 80 (the SC runs have a 60k stop), each run keeps its own stops (stops_of). The run
# folder of an extra run on the box gets the HEAD_FLAGS of [E+Lrep] (the local copy), no HEAD_LOOKAHEAD and MAX_HEADS=8.
# v5 (19:0x UTC, a copy): the order of the heads of the orchestrator ("the credit may end before the queue does"): free GPUs take the
# 10k heads, then the 40k heads, then the 80k heads, then the 20k heads, for the ablation rows and [BN]; then the [SC64]/[SC128b] heads
# last (step 4, in the same order, and their 60k heads at the very end). A running head keeps running.
# v6 (20:4x UTC, a copy): the queue change of the orchestrator (20:40 UTC): the 20k heads and the small-model heads at 10k to 60k
# are cancelled (claim folders "cancelled by the orchestrator": the claim test skips them). Row 6 (GRU) trains on cf-513bb; "take
# one [of its heads] only if its peak fits 32 GB": HEAD_SKIP (default "6 10") lists the rows whose heads this box does not take
# (a head that runs out of memory fails 3 times and holds its claim). Row 10 waits (no money).
# v7 (21:0x UTC, a copy): the orders of the user via the orchestrator (21:05 UTC): the 27 cancelled heads are back (their claim
# folders are gone); the small blue models ([SC64], [SC128b]) come last, each stop in the order LOW_STOPS="80 60 40 20 10" («But you
# start by the last 80k head»). The drain by price: with DRAIN_BELOW=<n> above 0, the box claims no new job when fewer than n jobs are
# open (a head whose save pair is in S3, with no claim, not of a row of HEAD_SKIP); the drain holds from then on (DRAINING=1 at a new
# start), the scores of its own heads still run, then the event NO JOB. cf-513az: 16, cf-513ba: 8, cf-513ba: 0 (it drains last).
# v8 (23:5x UTC, a copy): the heads of row 10 (dropout) join the queue as normal heads (the orchestrator, 23:55 UTC: "the heads of
# the dropout run fit 32 GB [...] Use the code snapshot df669ea0 for their head and scores"); the GRU heads never (HEAD_SKIP="6").
# Each run has its own score code (SSHA, the sha8 of SCORE_CODE of the run folder that the box uses): a row whose elisa run folder
# box_train/<run> names another HEAD_CODE than code_f2c21236 (row 10: code_df669ea0, made by the runner of cf-513bc) gets that folder
# on the box (as an extra run: MAX_HEADS=8, the HEAD_FLAGS of [E+Lrep], no HEAD_LOOKAHEAD), and its code folder must be on the box.
# v9 (00:3x UTC 2026-12-23, a copy): the 2 jobs of the user for the "Forecast heads" appendix (the orchestrator: "first place on your
# next 2 free GPUs"): step 0 of a free GPU claims ablation_claims/<[E+Lrep]>_80k_<variant> (variants resblock30k, linear15k) and starts
# special_head_ba.sh <variant> <GPU>; the GPU is busy until logs/special_<variant>.done exists (BUSY "special:<variant>").
# v10 (00:3x UTC, a copy): PRIO_HEADS="<id>:<k> ..." (default "SC64:80 SC128b:80", the orchestrator, 00:25 UTC: "the 80k heads of the
# two small blue models [...] take the next 2 free GPUs, before all other open jobs") = step 0b, after the special heads and before the
# scores of the own heads; their other stops stay in step 4.
# v11 (02:0x UTC, a copy): the orchestrator, 01:55 UTC: the heads of blue seed 2 (row C0 of rows_ba.tsv, trained on cf-513be) are jobs
# of the paper (step 2); the heads of the 9+9 run (L9 of extra_heads_ba.tsv, code df669ea0, stops 10 20 40 80 130) join the low group
# with the small blue heads, "lowest step first": LOW_STOPS="10 20 40 60 80 130"; STOPS gets 130. The main PID goes to logs/jobs_ba.pid.
#   [PRIO_HEADS="..."] [DRAIN_BELOW=<n>] [DRAINING=1] [HEAD_SKIP="6"] [BUSY_INIT="..."] setsid -f nohup bash jobs_ba_v11.sh >> logs/jobs_ba.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ba; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=root@76.71.90.228; P=33045; LABEL=cf-513ba; GPUS="0 1 2 3 4 5 6 7"; C=$CF/ablation_claims
SEEDER=$CF/runner/seed_save_to_head_box.py; STOPS="10 40 80 20 60 130"; LABS="ts ts_c8192 ts_c1024"; SHA=f2c21236; WIN=32768   # v5: STOPS = the order of the heads (the orchestrator)
source "$W/lib_ba.sh"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) jobs_ba: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
declare -A BUSY=() HEADDONE=() SCORED=() PULLED=() ENDED=() OOM=() MYHEAD=() ROWOF=() STOPS_OF=() EXTRA=() LOW=()
NAMES=(); for r in $(all_rows); do n=$(run_of "$r"); NAMES+=("$n"); ROWOF[$n]=$r; STOPS_OF[$n]=$(stops_of "$r"); done
for r in $(extra_ids); do n=$(run_of "$r"); NAMES+=("$n"); ROWOF[$n]=$r; STOPS_OF[$n]=$(stops_of "$r"); EXTRA[$n]=1; [ "$(prio_of "$r")" = low ] && LOW[$n]=1; done
EL_HEAD_FLAGS="--covariates --data-root /workspace/gift --schedule linear --steps 15000"   # the HEAD_FLAGS of [E+Lrep] (the orchestrator)
has_stop() { case " ${STOPS_OF[$1]} " in *" $2 "*) return 0;; esac; return 1; }   # run k
HEAD_SKIP="${HEAD_SKIP-6}"   # v6: the rows whose heads this box does not take (v8: row 10 takes heads)
declare -A SSHA=() BOXTRAIN=()   # v8: the score code of each run; the runs whose run folder on the box is box_train/<run>
envval() { bash -c 'source "$1" > /dev/null 2>&1; printf %s "${!2}"' _ "$1" "$2"; }   # file variable
for n in "${NAMES[@]}"; do
  if [ -n "${EXTRA[$n]:-}" ]; then BOXTRAIN[$n]=1
  elif [ -s "$CF/box_train/$n/run.env" ] && [ "$(envval "$CF/box_train/$n/run.env" HEAD_CODE)" != /workspace/cf513/code_f2c21236 ]; then BOXTRAIN[$n]=1; fi
  if [ -n "${BOXTRAIN[$n]:-}" ]; then c=$(envval "$CF/box_train/$n/score.env" SCORE_CODE); c=${c##*/code_}; SSHA[$n]=${c:0:8}; else SSHA[$n]=f2c21236; fi
  [ -n "${SSHA[$n]}" ] || SSHA[$n]=f2c21236
done
SKIP_JOBS="${SKIP_JOBS-10:80 C0:80}"   # v13 (= v12 of cf-513ax): single jobs that this box does not take
skip_head() {  # run [k]: 0 when this box does not take the head (a row of HEAD_SKIP, or the job <id>:<k> of SKIP_JOBS)
  case " $HEAD_SKIP " in *" ${ROWOF[$1]} "*) return 0;; esac
  [ -n "${2:-}" ] && case " $SKIP_JOBS " in *" ${ROWOF[$1]}:$2 "*) return 0;; esac
  return 1
}
LOW_STOPS="10 20 40 60 80 130";   # v11: lowest step first (was 80 60 40 20 10)
echo $$ > "$L/jobs_ba.pid"   # v11: the main PID (kill only this PID: the watcher subshells have the same command line)
 DRAIN_BELOW="${DRAIN_BELOW:-0}"; DRAINING="${DRAINING:-}"   # v7
open_count() {  # v7: the open jobs: the heads whose save pair is in S3, with no claim, not of a row of HEAD_SKIP
  local n=0 run k
  for run in "${NAMES[@]}"; do
    skip_head "$run" && continue
    for k in $STOPS; do has_stop "$run" "$k" || continue; skip_head "$run" "$k" && continue; [ -d "$C/${run}_${k}k" ] && continue; in_s3 "$run" "$k" && n=$((n + 1)); done
  done
  echo "$n"
}
for x in ${BUSY_INIT:-}; do BUSY[${x%%=*}]=${x#*=}; done
owner() { cut -d' ' -f1 "$C/$1/owner.txt" 2> /dev/null; }
claim() {  # <claim name> <gpu>: 0 when this box now holds a new claim
  mkdir "$C/$1" 2> /dev/null || return 1
  echo "$LABEL $2 $(date -u +%FT%TZ)" > "$C/$1/owner.txt"; log "claim $1 (GPU $2)"
}
release() {  # <claim name>: a job of this box that did not start
  local n=${1:?}
  rm -f "${C:?}/$n/owner.txt"; rmdir "${C:?}/$n" 2> /dev/null; log "claim $n released (no start)"
}
in_s3() {  # run k: 0 when the save pair of run $1 at $2k is in S3 (the record of its puller)
  grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k_optimizer\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null \
    && grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null
}
available() {  # gpu
  [ -s "$L/READY_$LABEL" ] && [ -s "$L/SMOKE_DONE" ] || return 1
  [ -e "$L/HOLD_jobs" ] && return 1
  [ -e "$L/HOLD_gpu$1" ] && return 1
  return 0
}
start_score() {  # gpu run k label
  local g=$1 run=$2 k=$3 c=$4
  xb "cd $H/$run && CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_one.sh $k $c >> logs/score_loop.log 2>&1 < /dev/null" || return 1
  BUSY[$g]="score:$run:$k:$c"; SCORED[$run:$k:$c]=1
  log "GPU $g: score row ${ROWOF[$run]} ${k}k $c (score code ${SSHA[$run]})"
}
run_folder() {  # run: the run folder on the box (the staged one of make_run_ba.sh when the run trains on another box)
  local run=$1 d
  xb "[ -s $H/$run/run.env ]" && return 0
  d=$(mktemp -d "$W/head_folders.XXXX") || return 1
  if [ -n "${BOXTRAIN[$run]:-}" ]; then   # v3: an extra run (v8: or a row with another head code): its elisa run folder, MAX_HEADS=8
    local hc; hc=$(envval "$CF/box_train/$run/run.env" HEAD_CODE)
    xb "[ -s $hc/train_head.py ]" || { log "${ROWOF[$run]}: no code folder $hc on the box"; return 1; }
    mkdir -p "$d/$run" && cp -p "$CF/box_train/$run"/{run.env,run.sh,score.env,score_one.sh,follow_heads.sh,head_lookahead.py} "$d/$run/" \
      && sed -i -E -e 's/^MAX_HEADS=[0-9]+$/MAX_HEADS=8/' -e "s#^HEAD_FLAGS=.*#HEAD_FLAGS=\"$EL_HEAD_FLAGS\"#" -e 's/^HEAD_LOOKAHEAD=.*/HEAD_LOOKAHEAD=/' "$d/$run/run.env" \
      && grep -q -x 'MAX_HEADS=8' "$d/$run/run.env" && grep -q -x -F "HEAD_FLAGS=\"$EL_HEAD_FLAGS\"" "$d/$run/run.env" \
      && grep -q -x 'HEAD_LOOKAHEAD=' "$d/$run/run.env" \
      && timeout 600 rsync -a -e "ssh -p $P $O" "$d/$run/" "$B:$H/$run/" < /dev/null \
      && log "${ROWOF[$run]}: its elisa run folder (MAX_HEADS=8, the HEAD_FLAGS of [E+Lrep], no HEAD_LOOKAHEAD) on the box for its heads" && return 0
    return 1
  fi
  bash "$W/make_run_ba.sh" "${ROWOF[$run]}" 0 "$d" > "$L/make_run_head_$run.log" 2>&1 \
    && timeout 600 rsync -a -e "ssh -p $P $O" "$d/$run/" "$B:$H/$run/" < /dev/null \
    && log "row ${ROWOF[$run]}: the staged run folder on the box for its heads (make_run_head_$run.log)"
}
start_head() {  # gpu run k
  local g=$1 run=$2 k=$3 R=$H/$2 save m e csv final
  run_folder "$run" || { log "row ${ROWOF[$run]}: no run folder on the box"; return 1; }
  save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  if [ -z "$save" ]; then
    log "row ${ROWOF[$run]} ${k}k: the save pair from S3 to the box (seed_save_to_head_box.py)"
    timeout 1800 "$PY" "$SEEDER" "$run" "$B" "$P" "$k" >> "$L/seed_${LABEL}.log" 2>&1 || log "row ${ROWOF[$run]} ${k}k: the seed failed (seed_${LABEL}.log)"
    save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  fi
  [ -n "$save" ] || { log "row ${ROWOF[$run]} ${k}k: no whole save on the box"; return 1; }
  m=$(T=300 xb "md5sum $R/checkpoints/$save.pth" | cut -c1-32)
  e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$run/ckpt/$save.pth" 2> /dev/null)
  [ -n "$m" ] && [ "$m" = "$e" ] || { log "row ${ROWOF[$run]} ${k}k: the md5 of $save.pth on the box '$m', its S3 ETag '$e'"; return 1; }
  log "row ${ROWOF[$run]} ${k}k on GPU $g: $save.pth md5 $m = its S3 ETag"
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  xb "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final $g >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (STOPS=$k CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null)" \
    || { log "row ${ROWOF[$run]} ${k}k: no start on GPU $g"; return 1; }
  BUSY[$g]="head:$run:$k"; MYHEAD[$run:$k]=1
  (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=none LABELS=" " SLEEP=240 EVENTS=$L/events.log \
    setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k_head.log" 2>&1 < /dev/null)
  ( seen=""; for i in $(seq 1 40); do
      seen=$(xb "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_${k}k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
    done
    [ "${seen#* steps of }" = "256 windows of $WIN values" ] || ev "HEAD PROBLEM row ${ROWOF[$run]} ${k}k on GPU $g: the head log says '${seen:-nothing in 10 min}'"
    end=$(( $(date +%s) + 3600 ))
    until [ "$(xb "tail -n 1 $R/logs/head${k}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do
      [ "$(date +%s)" -lt "$end" ] || { ev "HEAD PROBLEM row ${ROWOF[$run]} ${k}k on GPU $g: fewer than 600 rows after 60 min"; exit 0; }; sleep 30; done
    mkdir -p "$L/head_${run}_${k}k"
    scp -q -P "$P" $O "$B:$R/logs/head${k}_rows.tsv" "$B:$R/logs/head${k}_gpu.csv" "$L/head_${run}_${k}k/"
    ev "HEAD START row ${ROWOF[$run]} ${k}k on $LABEL GPU $g: $seen; $(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')" ) &
  return 0
}
start_trainer() {  # gpu run
  local g=$1 run=$2 row=${ROWOF[$2]}
  if [ -e "$CF/box_train/$run" ]; then log "row $row: box_train/$run exists before the claim of this box"; return 1; fi
  bash "$W/make_run_ba.sh" "$row" "$g" "$CF/box_train" > "$L/make_run_$row.log" 2>&1 || { log "row $row: make_run_ba.sh failed (make_run_$row.log)"; return 1; }
  if ! diff <(grep -v -E '^export CUDA_VISIBLE_DEVICES=' "$CF/box_train/$run/run.env") <(grep -v -E '^export CUDA_VISIBLE_DEVICES=' "$W/staged/$run/run.env") > /dev/null; then
    log "row $row: run.env differs from the staged run.env (the smoke test) beyond the GPU line"; return 1
  fi
  (cd "$W" && setsid -f nohup bash start_ba.sh "$run" "$g" >> "$L/start_$run.log" 2>&1 < /dev/null)
  (cd "$W" && RUNS=$run setsid -f nohup bash watch_ba.sh >> "$L/watch_ba_$row.log" 2>&1 < /dev/null)
  (cd "$W" && setsid -f nohup bash end_copy_ba.sh "$run" >> "$L/end_copy_$run.log" 2>&1 < /dev/null)
  BUSY[$g]="trainer:$run"; log "GPU $g: trainer row $row $run (start_ba.sh, log start_$run.log; watch_ba_$row.log; end_copy_$run.log)"
  sleep 30   # v2 (13:4x UTC): 8 starts at one time opened about 24 ssh connections and the sshd of the box refused some (4 aborts)
}
trainer_ended() {  # run gpu: 0 when the trainer of the run has ended (supervise.sh), or its start aborted (then HOLD_gpu<g>)
  [ -n "${ENDED[$1]:-}" ] && return 0
  if [ "$(xb "grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $H/$1/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; then ENDED[$1]=1; return 0; fi
  # v2 (13:4x UTC): the abort is the last line of the start log (a new start_ba.sh of the run appends lines), and the ssh test must
  # answer (exit code 1: no supervise.sh of the run on the box; 255, no answer: no decision now)
  if tail -n 1 "$L/start_$1.log" 2> /dev/null | grep -q "EVENT TRAINER START ABORT "; then
    xb "for p in \$(pgrep -f '^bash supervise[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $H/$1 ] && exit 0; done; exit 1"
    [ $? = 1 ] || return 1
    touch "$L/HOLD_gpu$2"; ENDED[$1]=1; ev "GPU HOLD $LABEL GPU $2: the start of $1 aborted (start_$1.log); the runner looks first"; return 0
  fi
  return 1
}
pull_scores() {  # the puller of the scores of each done head of this box, once
  local x run k
  for x in "${!MYHEAD[@]}"; do run=${x%:*}; k=${x#*:}
    [ -n "${HEADDONE[$run:$k]:-}" ] && [ -z "${PULLED[$run:$k]:-}" ] || continue
    (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=${SSHA[$run]} LABELS="$LABS" SLEEP=240 EVENTS=$L/events.log \
      setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k.log" 2>&1 < /dev/null)
    PULLED[$run:$k]=1; log "the puller of the scores of row ${ROWOF[$run]} ${k}k (score code ${SSHA[$run]})"
  done
}
SPECIALS="${SPECIALS-}"   # cf-513ba: no special head (v9 of cf-513ax: the 2 heads of the appendix belong to cf-513ax)
PRIO_HEADS="${PRIO_HEADS-SC64:80 SC128b:80}"   # v10: heads before all other open jobs
FILL_SCORES=${FILL_SCORES:-2400}   # v12: the scores of a running head after its end (the longest score; the others in parallel)
job_len() {  # run: the length in s of a new job of the run (a head and its 3 scores), for the fill rule (v12)
  case ${ROWOF[$1]} in L9) echo 18000 ;; SC64|SC128b) echo 3600 ;; *) echo 9000 ;; esac
}
last_end() {  # the latest end (epoch s) of the running jobs of this box (v12): a head: now + its ETA + FILL_SCORES; a score: now + 1800
  local x kind run k c now best=0 e eta; now=$(date +%s)
  for x in "${BUSY[@]}"; do
    IFS=: read -r kind run k c <<< "$x"
    case $kind in
      head) eta=$(xb "grep -E '^\[ *[0-9]+\]' $H/$run/logs/head_${k}k.log 2> /dev/null | tail -n 1" | sed -nE 's/.*ETA ([0-9.]+)h.*/\1/p')
            e=$(python3 -c "print(int($now + float('${eta:-2.0}') * 3600 + $FILL_SCORES))") ;;
      score) e=$((now + 1800)) ;;
      *) e=$((now + 3600)) ;;
    esac
    [ "$e" -gt "$best" ] && best=$e
  done
  echo "$best"
}
fits() {  # run: 0 when there is no drain, or when now + the length of a job of the run <= fill_end (the local of pick) (v12)
  [ -n "$DRAINING" ] || return 0
  [ $(( $(date +%s) + $(job_len "$1") )) -le "${fill_end:-0}" ]
}
pick() {  # GPU $1 is free: start the first job of the order; 1 when no job fits
  local g=$1 run k c v
  for v in $SPECIALS; do   # 0. v9: the special heads first
    [ -e "$L/special_$v.done" ] && continue
    claim "${EL}_80k_$v" "$g" || continue
    (cd "$W" && setsid -f nohup bash special_head_ba.sh "$v" "$g" >> "$L/special_$v.log" 2>&1 < /dev/null)
    BUSY[$g]="special:$v"; log "GPU $g: the special head $v (special_head_ba.sh, log special_$v.log)"; return 0
  done
  local x
  for x in $PRIO_HEADS; do   # 0b. v10: the priority heads
    run=$(run_of "${x%%:*}") || continue; k=${x#*:}
    skip_head "$run" "$k" && continue   # v13
    [ -d "$C/${run}_${k}k" ] && continue
    in_s3 "$run" "$k" || continue
    claim "${run}_${k}k" "$g" || continue
    start_head "$g" "$run" "$k" && return 0
    release "${run}_${k}k"
  done
  for k in $STOPS; do for run in "${NAMES[@]}"; do   # 1. the scores of the done heads of this box
    has_stop "$run" "$k" || continue
    [ -n "${MYHEAD[$run:$k]:-}" ] && [ -n "${HEADDONE[$run:$k]:-}" ] || continue
    for c in $LABS; do [ -n "${SCORED[$run:$k:$c]:-}" ] && continue; start_score "$g" "$run" "$k" "$c" && return 0; done
  done; done
  local fill_end=0   # v12: the fill rule of the drain
  if [ -z "$DRAINING" ] && [ "$DRAIN_BELOW" -gt 0 ]; then
    local open; open=$(open_count)
    if [ "$open" -lt "$DRAIN_BELOW" ]; then
      DRAINING=1; ev "DRAIN $LABEL: $open open jobs, fewer than $DRAIN_BELOW: from now only the jobs that end before the last running job of the box (the orders of 21:05 and 03:1x UTC)"
    fi
  fi
  if [ -n "$DRAINING" ]; then
    fill_end=$(last_end)
    [ "$fill_end" -gt 0 ] || return 1   # no running job: no new claim
  fi
  for k in $STOPS; do for run in "${NAMES[@]}"; do   # 2. the heads of the saves in S3, in the head order of STOPS (v5)
    has_stop "$run" "$k" || continue
    skip_head "$run" "$k" && continue   # v6 (v13: and SKIP_JOBS)
    [ -n "${LOW[$run]:-}" ] && continue   # v4: the low-priority jobs come in step 4
    [ -d "$C/${run}_${k}k" ] && continue
    in_s3 "$run" "$k" || continue
    fits "$run" || continue   # v12
    claim "${run}_${k}k" "$g" || continue
    start_head "$g" "$run" "$k" && { [ -n "$DRAINING" ] && log "GPU $g: the fill rule: row ${ROWOF[$run]} ${k}k ends before $(date -u -d @$fill_end +%T)"; return 0; }
    release "${run}_${k}k"
  done; done

  for run in "${NAMES[@]}"; do   # 3. the trainers in the order of the tables
    [ -n "$DRAINING" ] && break   # v12: no new trainer in the drain
    [ -n "${EXTRA[$run]:-}" ] && continue
    [ -d "$C/$run" ] && continue
    grep -q -x -F "${ROWOF[$run]}" "$L/SMOKE_DONE" 2> /dev/null || continue
    claim "$run" "$g" || continue
    start_trainer "$g" "$run" && return 0
    release "$run"
  done
  for k in $LOW_STOPS; do for run in "${NAMES[@]}"; do   # 4. v4: the low-priority heads (the last jobs of the queue), v7: in the order LOW_STOPS
    [ -n "${LOW[$run]:-}" ] && has_stop "$run" "$k" || continue
    skip_head "$run" "$k" && continue   # v13
    [ -d "$C/${run}_${k}k" ] && continue
    in_s3 "$run" "$k" || continue
    fits "$run" || continue   # v12
    claim "${run}_${k}k" "$g" || continue
    start_head "$g" "$run" "$k" && { [ -n "$DRAINING" ] && log "GPU $g: the fill rule: ${ROWOF[$run]} ${k}k ends before $(date -u -d @$fill_end +%T)"; return 0; }
    release "${run}_${k}k"
  done; done
  return 1
}
init_state() {  # a new start: the heads with <k>k.done and the scores with an end file "ok" of the claims of this box
  local d n run k f rest c x kind
  for d in "$C"/*/; do d=${d%/}; n=${d##*/}; [ "$(owner "$n")" = "$LABEL" ] || continue
    case $n in *_[0-9]*k) run=${n%_*k}; k=${n##*_}; k=${k%k}; MYHEAD[$run:$k]=1; [ -s "$L/pull_head_${run}_${k}k.log" ] && PULLED[$run:$k]=1 ;; esac
  done
  while read -r f rest; do
    run=${f%%/*}; [ -n "${ROWOF[$run]:-}" ] || continue
    case $f in
      */heads/*k.done) k=${f##*/}; k=${k%k.done}; HEADDONE[$run:$k]=1 ;;
      */eval/*/end) k=${f#*/eval/}; k=${k%%k/*}; c=${f%/end}; c=${c##*/}; [ "${c##*_}" = "${SSHA[$run]}" ] || continue; c=${c%_*}; [ "$rest" = ok ] && SCORED[$run:$k:$c]=1 ;;
    esac
  done < <(xb "cd $H && for f in */heads/*k.done */eval/*/*_*/end; do [ -s \$f ] && echo \"\$f \$(head -n 1 \$f)\"; done" 2> /dev/null)
  for x in "${BUSY[@]}"; do IFS=: read -r kind run k c <<< "$x"; [ "$kind" = score ] && SCORED[$run:$k:$c]=1; [ "$kind" = head ] && MYHEAD[$run:$k]=1; done
  log "state: my heads ${!MYHEAD[*]}; heads done ${!HEADDONE[*]}; scores done or running ${!SCORED[*]}; busy at the start: $(for g in "${!BUSY[@]}"; do printf '%s=%s ' "$g" "${BUSY[$g]}"; done)"
}
init_state
log "start (v13 of cf-513ba: v12 of cf-513ax + the fill rule of the drain; skip jobs $SKIP_JOBS; specials $SPECIALS, priority heads $PRIO_HEADS, score codes: $(for n in "${NAMES[@]}"; do [ "${SSHA[$n]}" = f2c21236 ] || printf "%s=%s " "${ROWOF[$n]}" "${SSHA[$n]}"; done)others f2c21236; head order $STOPS, low order $LOW_STOPS, drain below $DRAIN_BELOW${DRAINING:+ (DRAINING)}, no head of the rows $HEAD_SKIP): $LABEL GPUs $GPUS; ${#NAMES[@]} runs (extra: ${!EXTRA[*]}; low: ${!LOW[*]}); stops $STOPS (each run: stops_of); score labels $LABS (score code $SHA); queue $C"
last_nojob=0; idle_since=0
while :; do
  for g in $GPUS; do
    if [ -n "${BUSY[$g]:-}" ]; then
      IFS=: read -r kind run k c <<< "${BUSY[$g]}"
      case $kind in
        trainer) trainer_ended "$run" "$g" && { log "GPU $g: the trainer of row ${ROWOF[$run]} ended"; unset "BUSY[$g]"; } ;;
        special) [ -s "$L/special_$run.done" ] && { log "GPU $g: the special head $run: $(cat "$L/special_$run.done")"; unset "BUSY[$g]"; } ;;
        head)
          if [ -z "${OOM[$run:$k]:-}" ] && [ "$(xb "grep -c -i 'out of memory' $H/$run/logs/head_${k}k.log 2> /dev/null")" -gt 0 ] 2> /dev/null; then
            OOM[$run:$k]=1; ev "HEAD OOM row ${ROWOF[$run]} ${k}k on GPU $g: $(xb "grep -i -m 1 'out of memory' $H/$run/logs/head_${k}k.log" | cut -c1-160)"
          fi
          if [ "$(xb "[ -s $H/$run/heads/${k}k.done ] && echo yes")" = yes ]; then
            ev "HEAD END row ${ROWOF[$run]} ${k}k on $LABEL GPU $g: $(xb "grep -h -E '^\[ *15000\]' $H/$run/logs/head_${k}k.log 2> /dev/null | tail -n 1 | cut -c1-90")"
            HEADDONE[$run:$k]=1; unset "BUSY[$g]"
          elif xb "grep -q '${k}k: HEAD FAILED' $H/$run/logs/follow_heads.log 2> /dev/null"; then
            ev "HEAD FAILED row ${ROWOF[$run]} ${k}k on $LABEL GPU $g"; unset "BUSY[$g]"; for c in $LABS; do SCORED[$run:$k:$c]=failed; done
          fi ;;
        score)
          e=$(xb "cat $H/$run/eval/${k}k/${c}_${SSHA[$run]}/end 2> /dev/null")
          if [ -n "$e" ]; then [ "$e" = ok ] || ev "SCORE FAILED row ${ROWOF[$run]} ${k}k $c on $LABEL GPU $g (3 tries)"; log "GPU $g: score row ${ROWOF[$run]} ${k}k $c: $e"; unset "BUSY[$g]"; fi ;;
      esac
    fi
    [ -z "${BUSY[$g]:-}" ] || continue
    available "$g" || continue
    pick "$g" || true
  done
  pull_scores
  if [ "${#BUSY[@]}" = 0 ] && [ -s "$L/SMOKE_DONE" ]; then
    [ "$idle_since" = 0 ] && idle_since=$(date +%s)
    if [ $(( $(date +%s) - idle_since )) -ge 120 ] && [ $(( $(date +%s) - last_nojob )) -ge 3600 ]; then
      ev "NO JOB $LABEL: no GPU has a job and no open job fits for 2 min"; last_nojob=$(date +%s)
    fi
  else idle_since=0; fi
  sleep 60
done
