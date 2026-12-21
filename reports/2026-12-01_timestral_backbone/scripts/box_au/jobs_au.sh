#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): the dispatcher of the box cf-513au (2x RTX 5090). jobs_at.sh of box_at (the head box
# cf-513at) with these changes:
#   - The claims: the shared head queue of the 4 boxes (head_claims/README.md, the order of the orchestrator of 20:0x UTC). Before a
#     head starts: mkdir head_claims/<run>_<k>k (atomic), then "<box> <GPU> <UTC time>" in owner.txt. A claim of another box there,
#     or in the old claims folders of the runners (runner/box_ar, box_as, box_at: logs/claims/head_<run>_<k>k/box), takes the stop
#     out of ORDER. This box also writes its claim in the old folder of the runner that owns the run (box_ar for [S64], [C] + L_rep,
#     blue and orange; box_as for [E] and [E+Lrep]), so that the old dispatchers (jobs_ar_v9.sh, jobs_at.sh) skip the stop.
#   - ORDER (run_jobs_au.sh): first the stops of this box ([S64] and [S128]: 80k first, then the lowest step), then the order of
#     head_claims/README.md for the stops of the other boxes. A free GPU takes (1) a score of a stop whose head is done, (2) the head
#     of the first stop of ORDER whose save pair is in S3 and that has no claim.
#   - Each head reads the local copy (HEAD_DATA=local). The brief: "every head and trainer reads the local copy". No head starts
#     before logs/READY_cf-513au.
#   - logs/HOLD_gpu<g>: no new job on GPU g. logs/SCORES_ONLY_gpu<g>: only scores on GPU g (GPU 0 beside the [S128] trainer: a head
#     beside it only if the sum of the peaks stays under 31 GB, and 7,170 + 24,834 MiB is above; a score peaks near 2 GB).
#     logs/HOLD_jobs: no new job at all.
#   - The event NO JOB when no GPU is held and each GPU has no job for 5 min (the README: "no trainer, no head, no score and no
#     unclaimed stop that it can take"). The loop does not end: a new save in S3 gives a new job.
# The rest is jobs_at.sh: the seed of a save pair from S3, md5 of the box save = its S3 ETag, the check before the first head of each
# run (first_head_check.py), head_sampler.sh and follow_heads.sh with STOPS=<k>, the event HEAD START at 600 rows (rate and peak), the
# pullers pull_head_v4.sh (the head final and its optimizer file to S3; the 3 scores to elisa with the 97-row check; STOP COMPLETE).
#   RUNS="..." ORDER="..." setsid -f nohup bash jobs_au.sh >> logs/jobs_au.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
B=${BOX:-root@159.48.242.3}; P=${PORT:-51656}; LABEL=${LABEL:-cf-513au}; GPUS="${GPUS:-0 1}"; HC=$CF/head_claims
SEEDER=$CF/runner/seed_save_to_head_box.py
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
declare -A STP=() WIN=() LABS=() SHORT=() SSHA=() HCODE=() WANT=() OWNOLD=() BUSY=() HEADDONE=() SCORED=() PULLED=() S3HAS=() OOM=()
declare -A CHECKED=() HELD=() STARTED=() IDLE=() IDLEREP=()
NAMES=()
for spec in ${RUNS:?}; do
  IFS=: read -r run stops w labs short <<< "$spec"
  NAMES+=("$run"); STP[$run]=${stops//,/ }; WIN[$run]=$w; LABS[$run]=${labs//,/ }; SHORT[$run]=$short
  c=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"' _ "$W/runs/$run/score.env"); c=${c##*/code_}; SSHA[$run]=${c:0:8}
  HCODE[$run]=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$HEAD_CODE"' _ "$W/runs/$run/run.env")
  case $run in *_sphere_*) WANT[$run]=true;; *) WANT[$run]=false;; esac
  case $run in
    *d256h8_align_cov_rep0_sphere_*|*d256h8_align_cov_rep1c_sphere_*) OWNOLD[$run]=$CF/runner/box_as/logs/claims ;;
    *tau25_cw20_*|*d256h8_align_cov_rep1c_p16_*|*d64h4_l3_*) OWNOLD[$run]=$CF/runner/box_ar/logs/claims ;;
    *) OWNOLD[$run]="" ;;
  esac
  [ -n "${SSHA[$run]}" ] && [ -n "${HCODE[$run]}" ] || { echo "no score code or head code for $run in $W/runs/$run"; exit 2; }
done
ORDER=(${ORDER:?})
log() { echo "$(date -u +%FT%TZ) jobs_au ($LABEL): $*"; }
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
  out=$(timeout 300 "$PY" "$W/s3_pairs_at.py" "${specs[@]}" 2>> "$L/s3_pairs_au.err") || { log "s3_pairs_at.py failed (s3_pairs_au.err)"; return 0; }
  while read -r run k _; do
    [ -n "$run" ] || continue
    [ -z "${S3HAS[$run:$k]:-}" ] && log "${SHORT[$run]} ${k}k: the save pair is in S3"
    S3HAS[$run:$k]=1
  done <<< "$out"
}
holder() {  # run k: the box of another claim on the stop (head_claims, then the old claims folders), or nothing
  local f o b
  f=$HC/${1}_${2}k/owner.txt
  if [ -d "$HC/${1}_${2}k" ]; then
    b=$(cut -d' ' -f1 "$f" 2> /dev/null); [ -n "$b" ] || b="(no owner.txt yet)"
    [ "$b" != "$LABEL" ] && { echo "$b"; return; }
  fi
  for o in box_ar box_as box_at; do
    b=$(cut -d' ' -f1 "$CF/runner/$o/logs/claims/head_${1}_${2}k/box" 2> /dev/null)
    [ -n "$b" ] && [ "$b" != "$LABEL" ] && { echo "$b"; return; }
  done
}
claim() {  # run k gpu: 0 when this box holds the claim (new or its own), 1 when another box holds it
  local b
  b=$(holder "$1" "$2"); [ -z "$b" ] || return 1
  if mkdir "$HC/${1}_${2}k" 2> /dev/null; then
    echo "$LABEL $3 $(date -u +%FT%TZ)" > "$HC/${1}_${2}k/owner.txt"
  else
    [ "$(cut -d' ' -f1 "$HC/${1}_${2}k/owner.txt" 2> /dev/null)" = "$LABEL" ] || return 1
  fi
  if [ -n "${OWNOLD[$1]}" ] && mkdir "${OWNOLD[$1]}/head_${1}_${2}k" 2> /dev/null; then
    echo "$LABEL $(date -u +%FT%TZ)" > "${OWNOLD[$1]}/head_${1}_${2}k/box"
  fi
  return 0
}
release() {  # run k: a head that did not start: the claims of this box go
  if [ "$(cut -d' ' -f1 "$HC/${1}_${2}k/owner.txt" 2> /dev/null)" = "$LABEL" ]; then rm -f "$HC/${1}_${2}k/owner.txt"; rmdir "$HC/${1}_${2}k" 2> /dev/null; fi
  if [ -n "${OWNOLD[$1]}" ] && [ "$(cut -d' ' -f1 "${OWNOLD[$1]}/head_${1}_${2}k/box" 2> /dev/null)" = "$LABEL" ]; then
    rm -f "${OWNOLD[$1]}/head_${1}_${2}k/box"; rmdir "${OWNOLD[$1]}/head_${1}_${2}k" 2> /dev/null
  fi
}
other_box() {  # run k box: another box holds the head: the stop leaves ORDER
  local q=() x c
  for x in "${ORDER[@]}"; do [ "$x" = "$1:$2" ] || q+=("$x"); done; ORDER=("${q[@]}")
  for c in ${LABS[$1]}; do SCORED[$1:$2:$c]=other; done
  log "OTHER BOX ${SHORT[$1]} ${2}k: the claim of $3: not on $LABEL"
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
  local g=$1 run=$2 k=$3 R=$H/$2 save m e csv final
  save=$(xb "ls $R/checkpoints/ 2> /dev/null | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  if [ -z "$save" ]; then   # the pair from S3 first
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
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  xb "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final $g >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (HEAD_DATA=local STOPS=$k CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null)" \
    || { log "${SHORT[$run]} ${k}k: no start on GPU $g"; return 1; }
  BUSY[$g]="head:$run:$k"; STARTED[$run:$k]=local; IDLE[$g]=""; IDLEREP[$g]=""
  ev "HEAD BEGIN ${SHORT[$run]} ${k}k on $LABEL GPU $g: $save.pth (md5 = S3 ETag), data local, head code ${HCODE[$run]##*/}; claim head_claims/${run}_${k}k"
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
    ev "HEAD START ${SHORT[$run]} ${k}k on $LABEL GPU $g (data local): $seen; $(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')" ) &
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
pick() {  # GPU $1 is free: (1) a score of a stop whose head is done, by ORDER (a started stop ends first); (2) the head of the first
  # stop of ORDER whose save pair is in S3 and that has no claim of another box. v2 (21:1x UTC): a GPU with logs/SCORES_ONLY_gpu<g>
  # (GPU 0 beside the [S128] trainer: a score peaks near 2 GB, a head near 25 GB) takes only scores; while such a GPU exists, the
  # other GPUs take a head first, then a score.
  local g=$1
  if [ -e "$L/SCORES_ONLY_gpu$g" ]; then pick_score "$g"; return; fi
  if compgen -G "$L/SCORES_ONLY_gpu*" > /dev/null; then pick_head "$g" || pick_score "$g"; return; fi
  pick_score "$g" || pick_head "$g"
}
pick_score() {  # GPU $1: the first score of a stop whose head is done, by ORDER
  local g=$1 x run k c
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -n "${HEADDONE[$x]:-}" ] || continue
    for c in ${LABS[$run]}; do
      [ -n "${SCORED[$run:$k:$c]:-}" ] && continue
      start_score "$g" "$run" "$k" "$c" && return 0
    done
  done
  return 1
}
pick_head() {  # GPU $1: the head of the first stop of ORDER whose save pair is in S3 and that has no claim of another box
  local g=$1 x run k b
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -z "${STARTED[$x]:-}" ] && [ -z "${HEADDONE[$x]:-}" ] && [ -z "${HELD[$run]:-}" ] && [ -n "${S3HAS[$x]:-}" ] || continue
    if ! claim "$run" "$k" "$g"; then b=$(holder "$run" "$k"); other_box "$run" "$k" "${b:-another box}"; return 1; fi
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
drop_claimed() {  # the stops of ORDER with no head here that another box claimed leave ORDER (each minute)
  local x run k b
  for x in "${ORDER[@]}"; do
    run=${x%:*}; k=${x#*:}
    [ -z "${STARTED[$x]:-}" ] && [ -z "${HEADDONE[$x]:-}" ] || continue
    b=$(holder "$run" "$k"); [ -n "$b" ] && other_box "$run" "$k" "$b"
  done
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
  drop_claimed
  log "state from the box: heads done ${!HEADDONE[*]}; scores done or running ${!SCORED[*]}; busy ${BUSY[*]}; first checks ${!CHECKED[*]}"
}
until [ -s "$L/READY_$LABEL" ]; do   # each head reads the local copy
  grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { log "the check of the local copy failed: no job"; exit 2; }
  sleep 20
done
log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
init_state
log "start: runs $(for r in "${NAMES[@]}"; do printf "%s(%s, code %s, score %s) " "${SHORT[$r]}" "${STP[$r]}" "${HCODE[$r]##*/}" "${SSHA[$r]}"; done); order ${ORDER[*]}; GPUs $GPUS"
NOJOB=""
while :; do
  s3_refresh
  drop_claimed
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
    [ -e "$L/HOLD_gpu$g" ] && { IDLE[$g]=""; IDLEREP[$g]=""; continue; }
    pick "$g" && continue
    [ -e "$L/SCORES_ONLY_gpu$g" ] && { IDLE[$g]=""; IDLEREP[$g]=""; continue; }   # it runs the trainer: never idle
    [ -n "${IDLE[$g]:-}" ] || IDLE[$g]=$(date +%s)
    if [ -z "${IDLEREP[$g]:-}" ] && [ $(( $(date +%s) - ${IDLE[$g]} )) -ge 300 ]; then
      IDLEREP[$g]=1; ev "GPU IDLE $LABEL GPU $g: no job of the order is ready (since $(date -u -d @${IDLE[$g]} +%H:%M) UTC)"
    fi
  done
  idle_all=1; for g in $GPUS; do [ -n "${IDLEREP[$g]:-}" ] || idle_all=0; done   # a held GPU (the trainer) never counts as idle
  if [ "$idle_all" = 1 ] && [ -z "$NOJOB" ]; then
    NOJOB=1; ev "NO JOB $LABEL: no trainer, no head, no score, and no unclaimed stop with its save pair in S3 ($(remaining) stops of the order wait for a save)"
  fi
  [ "$idle_all" = 1 ] || NOJOB=""
  pull_scores
  sleep 60
done
