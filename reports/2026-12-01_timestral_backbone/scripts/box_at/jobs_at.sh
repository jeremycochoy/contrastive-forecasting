#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md): the dispatcher of the head box cf-513at (2x RTX 5090). The box trains nothing:
# each GPU takes heads and scores of the stops of the other boxes, as soon as the save pair of a stop is in S3. Parts of
# jobs_as.sh (v8, cf-513as): the claims, the seed of a save pair from S3, the check md5 of the box save = its S3 ETag, the head
# start (head_sampler.sh, follow_heads.sh with STOPS=<k>), the event HEAD START at 600 rows of the head CSV (rate and peak), the
# pullers pull_head_v4.sh (the head final and its optimizer file to S3 at the head start; the 3 scores to elisa with the 97-row
# check, then the event STOP COMPLETE), the events HEAD END, HEAD FAILED, HEAD OOM, SCORE FAILED, the file logs/HOLD_jobs.
# The changes for the head box:
#   - RUNS: "<run>:<stops, comma-separated>:<window>:<score labels, comma-separated>:<short name>". No trainer on this box.
#   - ORDER: "<run>:<k> ..." in the order of the brief (the user, through the orchestrator): first the order 1 of the
#     orchestrator (14:2x UTC: the 20k stop of [C] + L_rep), then 1. [E] and [E+Lrep] 10k to 60k ([E] first at the same step),
#     2. [S64] and [S128] 10k to 80k, 3. blue and orange 10k to 60k; in each part the lowest step first.
#   - A free GPU takes (1) a score of a stop whose head is done, by ORDER: the brief, "Each stop: train_head.py [...], then 3
#     scores", thus a started stop ends first (a score takes 4 to 35 min, a head 0.6 to 1.8 h); (2) the head of the first stop
#     of ORDER whose save pair is in S3 (s3_pairs_at.py: one listing of S3 each minute). The brief: "A free GPU takes the next
#     stop by this order". The user (through the orchestrator, 14:2x UTC): "no idle GPU".
#   - The source of the data of a head: the local copy (HEAD_DATA=local, the HEAD_FLAGS of run C) when logs/READY_cf-513at
#     exists, else the Hub stream (HEAD_DATA=hub: no --data-root, 4 chunks in flight; the order of the orchestrator, 14:2x UTC).
#   - Before the first head of each run (the brief): box/first_head_check.py with the head code of the run: the save loads with
#     the sphere (the buffer transformer.latent_sphere) for a sphere run, with no sphere for [C] + L_rep. The head code is the
#     code of the trainer (make_runs_at.sh takes CODE of the run.env of the trainer). A FAIL holds the run (event).
#   - The claims: logs/claims/head_<run>_<k>k of this box; a claim of another box in the claims folder of the runner that owns
#     the run (box_as for [E] and [E+Lrep], box_ar for blue, orange and [C] + L_rep) takes the stop out of ORDER.
#   - A new start reads the box: the heads with <k>k.done, the scores with an end file "ok", the jobs that run (busy_jobs.sh).
#   - The event HEAD BEGIN at each head start (for the message to the runner that owns the run). The event GPU IDLE when a GPU
#     has no job for 5 min, and BOTH GPUS IDLE when no GPU has a job (the order of the orchestrator: "Tell me at once when both
#     GPUs would idle").
#   - v2 (20:15 UTC, the order of the user through the orchestrator: no GPU pays twice for the same compute): the shared head
#     queue of the 4 boxes, /home/jupyter/cf_runs/cf-513/head_claims/README.md. Before a head starts: mkdir head_claims/<run>_<k>k
#     (atomic) and "<box> <GPU> <UTC time>" in its owner.txt; a claim of another box takes the stop out of ORDER. ORDER (from
#     run_jobs_at.sh) is the order of the README: [E] and [E+Lrep] (80k when it exists, then the lowest step), [C] + L_rep, [S64]
#     and [S128] (80k first), blue and orange (80k first). The scores of a head that is done on this box come first.
#   - v3 (22:5x UTC, "Consolidation on one box" in head_claims/README.md): PIN="<run>:<k>:<GPU> ...": each job of such a stop (its
#     head and its scores) starts only on that GPU. Thus the last stop of the box ends at most 15 min after its last running job.
#   RUNS="..." ORDER="..." [PIN="..."] setsid -f nohup bash jobs_at.sh >> logs/jobs_at.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_at; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=${BOX:-root@207.32.164.220}; P=${PORT:-40908}; LABEL=${LABEL:-cf-513at}; GPUS="${GPUS:-0 1}"; C=$L/claims; mkdir -p "$C"
SEEDER=$CF/runner/seed_save_to_head_box.py
HC=$CF/head_claims   # v2: the shared claims of the 4 boxes (head_claims/README.md)
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
declare -A STP=() WIN=() LABS=() SHORT=() SSHA=() HCODE=() WANT=() OWN=() BUSY=() HEADDONE=() SCORED=() PULLED=() S3HAS=() OOM=()
declare -A CHECKED=() HELD=() STARTED=() IDLE=() IDLEREP=()
NAMES=()
for spec in ${RUNS:?}; do
  IFS=: read -r run stops w labs short <<< "$spec"
  NAMES+=("$run"); STP[$run]=${stops//,/ }; WIN[$run]=$w; LABS[$run]=${labs//,/ }; SHORT[$run]=$short
  c=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"' _ "$W/runs/$run/score.env"); c=${c##*/code_}; SSHA[$run]=${c:0:8}
  HCODE[$run]=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_CODE"' _ "$W/runs/$run/run.env")
  case $run in *_sphere_*) WANT[$run]=true;; *) WANT[$run]=false;; esac
  case $run in
    *d256h8_align_cov_rep0_sphere_*|*d256h8_align_cov_rep1c_sphere_*) OWN[$run]=$CF/runner/box_as/logs/claims ;;
    *tau25_cw20_*|*d256h8_align_cov_rep1c_p16_*) OWN[$run]=$CF/runner/box_ar/logs/claims ;;
    *) OWN[$run]="" ;;
  esac
  [ -n "${SSHA[$run]}" ] && [ -n "${HCODE[$run]}" ] || { echo "no score code or head code for $run in $W/runs/$run"; exit 2; }
done
ORDER=(${ORDER:?})
declare -A PINS=(); for x in ${PIN:-}; do PINS[${x%:*}]=${x##*:}; done   # v3: run:k -> the GPU of its jobs
log() { echo "$(date -u +%FT%TZ) jobs_at ($LABEL): $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
xb() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
s3_refresh() {  # S3HAS for each stop of ORDER that has no head yet (one listing for each run)
  local x run k specs=() out
  declare -A want=()
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -z "${S3HAS[$x]:-}" ] && [ -z "${STARTED[$x]:-}" ] && [ -z "${HEADDONE[$x]:-}" ] && want[$run]="${want[$run]:-}$k,"
  done
  for run in "${!want[@]}"; do specs+=("$run:${want[$run]%,}"); done
  [ "${#specs[@]}" -gt 0 ] || return 0
  out=$(timeout 300 "$PY" "$W/s3_pairs_at.py" "${specs[@]}" 2>> "$L/s3_pairs_at.err") || { log "s3_pairs_at.py failed (s3_pairs_at.err)"; return 0; }
  while read -r run k _; do
    [ -n "$run" ] || continue
    [ -z "${S3HAS[$run:$k]:-}" ] && log "${SHORT[$run]} ${k}k: the save pair is in S3"
    S3HAS[$run:$k]=1
  done <<< "$out"
}
claim() {  # run k gpu: 0 when this box holds the claim of the stop (new or its own), 1 when another box holds it (v2: head_claims)
  local d=$HC/${1}_${2}k
  if mkdir "$d" 2> /dev/null; then echo "$LABEL $3 $(date -u +%FT%TZ)" > "$d/owner.txt"; return 0; fi
  [ -s "$d/owner.txt" ] || sleep 2   # the box that made the folder writes owner.txt right after its mkdir
  [ "$(cut -d' ' -f1 "$d/owner.txt" 2> /dev/null)" = "$LABEL" ]
}
release() { rm -f "$HC/${1}_${2}k/owner.txt"; rmdir "$HC/${1}_${2}k" 2> /dev/null; }   # run k: a head that did not start
other_box() {  # run k: another box holds the stop: it leaves ORDER (a log line, no event: the shared queue has many of them)
  local q=() x c
  for x in "${ORDER[@]}"; do [ "$x" = "$1:$2" ] || q+=("$x"); done; ORDER=("${q[@]}")
  for c in ${LABS[$1]}; do SCORED[$1:$2:$c]=other; done
  log "${SHORT[$1]} ${2}k: claimed by $(cat "$HC/${1}_${2}k/owner.txt" 2> /dev/null | cut -c1-60): not on this box"
}
first_check() {  # run save: the check before the first head of the run (box/first_head_check.py with the head code of the run)
  local run=$1 save=$2 f=$L/first_head_check_$1.log
  [ -n "${CHECKED[$run]:-}" ] && return 0
  if grep -q '^PASS' "$f" 2> /dev/null; then CHECKED[$run]=1; return 0; fi
  T=900 xb "cd /workspace && CUDA_VISIBLE_DEVICES= python3 -W ignore first_head_check.py ${HCODE[$run]} $save ${WANT[$run]}" > "$f" 2>&1
  echo "the head code ${HCODE[$run]} = the code of the trainer: $(grep -m 1 '^# The trainer:' "$W/runs/$run/run.env")" >> "$f"
  if grep -q '^PASS' "$f"; then
    CHECKED[$run]=1; ev "FIRST HEAD CHECK PASS ${SHORT[$run]}: $(grep -E '^(1|2|3)\. ' "$f" | paste -sd';'); head code ${HCODE[$run]##*/}"
    return 0
  fi
  HELD[$run]=1; ev "FIRST HEAD CHECK FAIL ${SHORT[$run]}: $(tail -n 3 "$f" | paste -sd' ' | cut -c1-300); the run is held"
  return 1
}
start_score() {  # gpu run k label
  local g=$1 run=$2 k=$3 c=$4
  xb "cd $H/$run && CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_one.sh $k $c >> logs/score_loop.log 2>&1 < /dev/null" || return 1
  BUSY[$g]="score:$run:$k:$c:${SSHA[$run]}"; SCORED[$run:$k:$c]=1; IDLE[$g]=""; IDLEREP[$g]=""
  log "GPU $g: score ${SHORT[$run]} ${k}k $c (score code ${SSHA[$run]})"
}
start_head() {  # gpu run k
  local g=$1 run=$2 k=$3 R=$H/$2 save m e csv final data
  save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  if [ -z "$save" ]; then   # the head box: the pair from S3 first
    log "${SHORT[$run]} ${k}k: the save pair from S3 to the box (seed_save_to_head_box.py)"
    timeout 1800 "$PY" "$SEEDER" "$run" "$B" "$P" "$k" >> "$L/seed_${LABEL}.log" 2>&1 || log "${SHORT[$run]} ${k}k: the seed failed (seed_${LABEL}.log)"
    save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  fi
  [ -n "$save" ] || { log "${SHORT[$run]} ${k}k: no whole save on the box: later"; return 1; }
  m=$(T=300 xb "md5sum $R/checkpoints/$save.pth" | cut -c1-32)
  e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$run/ckpt/$save.pth")
  [ -n "$m" ] && [ "$m" = "$e" ] || { log "${SHORT[$run]} ${k}k: the md5 of $save.pth on the box '$m', its S3 ETag '$e': later"; return 1; }
  log "${SHORT[$run]} ${k}k on GPU $g: $save.pth md5 $m = its S3 ETag"
  first_check "$run" "$R/checkpoints/$save.pth" || return 1
  if [ -s "$L/READY_$LABEL" ]; then data=local; else data=hub; fi
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  xb "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final $g >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (HEAD_DATA=$data STOPS=$k CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null)" \
    || { log "${SHORT[$run]} ${k}k: no start on GPU $g"; return 1; }
  BUSY[$g]="head:$run:$k"; STARTED[$run:$k]=$data; IDLE[$g]=""; IDLEREP[$g]=""
  ev "HEAD BEGIN ${SHORT[$run]} ${k}k on $LABEL GPU $g: $save.pth (md5 = S3 ETag), data $data, head code ${HCODE[$run]##*/}"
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
    ev "HEAD START ${SHORT[$run]} ${k}k on $LABEL GPU $g (data $data): $seen; $(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')" ) &
  return 0
}
pull_scores() {  # the puller of the scores of each done head, once
  local x run k
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -n "${HEADDONE[$x]:-}" ] && [ -z "${PULLED[$x]:-}" ] || continue
    (cd "$W" && BOX=$B PORT=$P RUN=$run LABEL=$LABEL SHA=${SSHA[$run]} LABELS="${LABS[$run]}" SLEEP=240 EVENTS=$L/events.log \
      setsid -f nohup bash pull_head_v4.sh "$k" >> "$L/pull_head_${run}_${k}k.log" 2>&1 < /dev/null)
    PULLED[$x]=1; log "the puller of the scores of ${SHORT[$run]} ${k}k (score code ${SSHA[$run]})"
  done
}
pick() {  # GPU $1 is free: (1) a score of a stop whose head is done, by ORDER (a stop is its head, then its 3 scores: a started
  # stop ends first); (2) the head of the first stop of ORDER whose save pair is in S3
  local g=$1 x run k c
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -n "${HEADDONE[$x]:-}" ] || continue
    [ -z "${PINS[$x]:-}" ] || [ "${PINS[$x]}" = "$g" ] || continue   # v3: a stop pinned to another GPU
    for c in ${LABS[$run]}; do
      [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
      start_score "$g" "$run" "$k" "$c" && return 0
    done
  done
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -z "${STARTED[$x]:-}" ] && [ -z "${HEADDONE[$x]:-}" ] && [ -z "${HELD[$run]:-}" ] && [ -n "${S3HAS[$x]:-}" ] || continue
    [ -z "${PINS[$x]:-}" ] || [ "${PINS[$x]}" = "$g" ] || continue   # v3: a stop pinned to another GPU
    claim "$run" "$k" "$g" || { other_box "$run" "$k"; continue; }
    start_head "$g" "$run" "$k" && return 0
    release "$run" "$k"
  done
  return 1
}
remaining() {  # the count of the stops of ORDER with a score still to start
  local n=0 x c
  for x in "${ORDER[@]}"; do for c in ${LABS[${x%:*}]}; do [ -n "${SCORED[$x:$c]:-}" ] || { n=$((n + 1)); break; }; done; done
  echo "$n"
}
init_state() {  # a new start: the heads with <k>k.done, the scores with an end file "ok", the jobs that run on the box
  local f rest run k c x globs="" kind
  for run in "${NAMES[@]}"; do globs="$globs $run/heads/*k.done $run/eval/*/*_${SSHA[$run]}/end"; done
  for x in "${ORDER[@]}"; do [ -s "$L/pull_head_${x%:*}_${x#*:}k.log" ] && PULLED[$x]=1; done
  for run in "${NAMES[@]}"; do grep -q '^PASS' "$L/first_head_check_$run.log" 2> /dev/null && CHECKED[$run]=1; done
  while read -r f rest; do
    run=${f%%/*}; [ -n "${STP[$run]:-}" ] || continue
    case $f in
      */heads/*k.done) k=${f##*/}; k=${k%k.done}; HEADDONE[$run:$k]=1 ;;
      */eval/*/end) k=${f#*/eval/}; k=${k%%k/*}; c=${f%_${SSHA[$run]}/end}; c=${c##*/}; [ "$rest" = ok ] && SCORED[$run:$k:$c]=1 ;;
    esac
  done < <(xb "cd $H && for f in $globs; do [ -s \$f ] && echo \"\$f \$(head -n 1 \$f)\"; done")
  while IFS='=' read -r g x; do   # the jobs that run: a score counts as started, a head as started
    [ -n "$g" ] || continue
    BUSY[$g]=$x; IFS=: read -r kind run k c <<< "$x"
    if [ "$kind" = score ]; then SCORED[$run:$k:$c]=1; BUSY[$g]="$x:${SSHA[$run]}"; else STARTED[$run:$k]=running; fi
  done < <(xb "bash $H/busy_jobs.sh")
  for x in "${ORDER[@]}"; do   # v2: the shared claims of another box at the start
    run=${x%:*}; k=${x#*:}
    [ -z "${STARTED[$x]:-}" ] && [ -z "${HEADDONE[$x]:-}" ] && [ -s "$HC/${run}_${k}k/owner.txt" ] \
      && [ "$(cut -d' ' -f1 "$HC/${run}_${k}k/owner.txt")" != "$LABEL" ] && other_box "$run" "$k"
  done
  log "state from the box: heads done ${!HEADDONE[*]}; scores done or running ${!SCORED[*]}; busy ${BUSY[*]}; first checks ${!CHECKED[*]}"
}
init_state
log "pins: ${!PINS[*]} -> ${PINS[*]}"
log "start: runs $(for r in "${NAMES[@]}"; do printf "%s(%s, code %s, score %s) " "${SHORT[$r]}" "${STP[$r]}" "${HCODE[$r]##*/}" "${SSHA[$r]}"; done); order ${ORDER[*]}"
while [ "$(remaining)" -gt 0 ] || [ "${#BUSY[@]}" -gt 0 ]; do
  s3_refresh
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
    [ -e "$L/HOLD_jobs" ] && continue
    pick "$g" && continue
    [ -n "${IDLE[$g]:-}" ] || IDLE[$g]=$(date +%s)
    if [ -z "${IDLEREP[$g]:-}" ] && [ $(( $(date +%s) - ${IDLE[$g]} )) -ge 300 ]; then
      IDLEREP[$g]=1; ev "GPU IDLE $LABEL GPU $g: no job of the order is ready (since $(date -u -d @${IDLE[$g]} +%H:%M) UTC)"
    fi
  done
  idle_all=1; for g in $GPUS; do [ -n "${IDLEREP[$g]:-}" ] || idle_all=0; done
  if [ "$idle_all" = 1 ] && [ -z "${BOTHREP:-}" ]; then BOTHREP=1; ev "BOTH GPUS IDLE $LABEL: no job of the order is ready"; fi
  [ "$idle_all" = 1 ] || BOTHREP=""
  pull_scores
  sleep 60
done
log "end: all heads and scores of the order done"
ev "JOBS END $LABEL: all heads and scores of the order ended"
