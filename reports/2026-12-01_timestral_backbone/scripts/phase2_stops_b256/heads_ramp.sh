#!/bin/bash
# cf#513, 2026-12-16: the head dispatcher of the 2 runs with the EMA ramp (the order of the user of about 11:35 UTC, through
# the orchestrator). Each stop (10k, 20k, 40k, 60k, 80k of each run) gets the head of the width-192 run (train_head.py of
# code_3c5e53e4 through follow_heads.sh: --covariates --data-root /workspace/gift --schedule linear --steps 15000,
# resblock, the default seed, 256 rows of 8,192 values) and 2 scores (score.env: 8,192 and 1,024). The workers:
#   ak   cf-513ak (1x RTX 5090), from READY_cf-513ak (its local copy checked), with no file logs/HOLD_cf-513ak;
#   al   cf-513al (1x RTX 5090, rented at 14:30 UTC: the credit grew), from READY_cf-513al;
#   aj0  GPU 0 of cf-513aj, after the end of the trainer of the run without L_rep (a head beside a trainer at 97 % GPU use
#        slows the trainer below 80 % of its speed);
#   aj1  GPU 1 of cf-513aj, after the end of the trainer of the run with L_rep.
# Each free worker takes the first stop of the queue whose save pair is in S3 (the record of the puller of the trainer).
# One head at one time on a worker. The scores run on the box of the head (its score loops: CUDA_VISIBLE_DEVICES=0 on both
# boxes; one score at one time on a box; a score can run beside a head). The phase-2 10k head (P2X, the order of the user
# of about 11:40 UTC, low priority: "in the first gap of a GPU") goes to a free GPU of cf-513aj when no stop is ready.
# For each head: the pair from S3 (ak: seed_save_to_head_box.py, md5 = ETag) or the md5 of the box save = its S3 ETag
# (aj); head_sampler.sh; follow_heads.sh with STOPS=<k>; the line "256 windows of 8192 values"; pull_head_v3.sh <k> (the
# head final and its optimizer file to S3, the 2 scores to elisa with the 97-row check); at 600 rows the rate near step
# 300 and the peak memory (an event line); at heads/<k>k.done an event line.
# WORKERS (default "aj0 aj1 ak") limits the workers. MIN_CREDIT (USD, default 0: no guard): no new head under it, and
# all heads stop under it while the rep1c trainer runs (the order of the orchestrator of about 13:58 UTC: 2 USD).
# BUSY_INIT ("<worker>=<run>:<k> ..."): the heads that train at the start (a new start of this script).
#   [QUEUE=... P2X=done WORKERS=aj0 MIN_CREDIT=2 BUSY_INIT=...] setsid -f nohup bash heads_ramp.sh >> logs/heads_ramp.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/scratch_b256; L=$W/logs; H=/workspace/cf513; PY=/home/jupyter/rnd/.venv/bin/python3
R0=timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k; R1=timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k
P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k
AJ=root@154.7.90.1; AJP=41198; AK=root@202.215.2.218; AKP=55585; AL=root@154.7.90.1; ALP=45857
QUEUE=(${QUEUE:-$R0:10 $R1:10 $R0:20 $R1:20 $R0:40 $R0:60 $R1:40 $R0:80 $R1:60 $R1:80})
P2X=${P2X:-pending}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date -u +%FT%TZ) heads_ramp: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
declare -A BUSY=() SEEN=() READY_RUN=() LOOPS=()
for x in ${BUSY_INIT:-}; do BUSY[${x%%=*}]=${x#*=}; done   # a head that trains at the start: <worker>=<run>:<k>
WORKERS=${WORKERS:-aj0 aj1 ak}; MIN_CREDIT=${MIN_CREDIT:-0}
credit() { awk 'NF >= 2 && $2 ~ /^[0-9.]+$/ {v = $2} END {print v}' "$L/credit.log"; }   # the last value read
credit_low() { local c; c=$(credit); [ "$MIN_CREDIT" != 0 ] && [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < $MIN_CREDIT else 1)"; }
r1_ended() { [ -n "${READY_RUN[$R1]:-}" ] || { [ "$(xb $AJ $AJP "grep -c 'stop file, end' $H/$R1/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null && READY_RUN[$R1]=1; }; }
stop_heads() {  # all heads of the 2 runs on cf-513aj (the credit guard)
  xb $AJ $AJP "for p in \$(pgrep -f '^bash [f]ollow_heads[.]sh'); do kill \$p; done; sleep 1; for p in \$(pgrep -f 'python3 .*/[t]rain_head[.]py '); do kill \$p; done"
  ev "HEADS STOPPED: the credit $(credit) USD is under $MIN_CREDIT USD before the end of the rep1c trainer"
}
box_of() { case $1 in ak) echo "$AK $AKP 0 cf-513ak";; al) echo "$AL $ALP 0 cf-513al";; aj0) echo "$AJ $AJP 0 cf-513aj";; aj1) echo "$AJ $AJP 1 cf-513aj";; esac; }
xb() { local b=$1 p=$2; shift 2; timeout "${T:-120}" ssh -n $O -p "$p" "$b" "$@"; }
short() { case $1 in $R0) echo "rep0";; $R1) echo "rep1c";; *) echo "phase 2";; esac; }
available() {  # 0 when the worker may take a head
  case $1 in
    ak) [ -s "$L/READY_cf-513ak" ] && [ ! -e "$L/HOLD_cf-513ak" ] ;;   # HOLD: the credit plan of the orchestrator (12:35 UTC)
    al) [ -s "$L/READY_cf-513al" ] ;;
    aj0) [ -n "${READY_RUN[$R0]:-}" ] || { [ "$(xb $AJ $AJP "grep -c 'stop file, end' $H/$R0/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null && READY_RUN[$R0]=1; } ;;
    aj1) [ -n "${READY_RUN[$R1]:-}" ] || { [ "$(xb $AJ $AJP "grep -c 'stop file, end' $H/$R1/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null && READY_RUN[$R1]=1; } ;;
  esac
}
in_s3() {  # 0 when the save pair of run $1 at $2k is in S3
  grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k_optimizer\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null \
    && grep -q -E "/ckpt/${1}(_r[0-9]+)?_${2}k\.pth$" "$CF/$1/s3_box_record.tsv" 2> /dev/null
}
score_loops() {  # the score loops of the 2 runs (and phase 2 on cf-513aj) on a box, once, with CUDA_VISIBLE_DEVICES=0
  local b=$1 p=$2 label=$3 run
  for run in $R0 $R1 ${4:-}; do
    [ -n "${LOOPS[$label:$run]:-}" ] && continue
    xb "$b" "$p" "cd $H/$run && rm -f score_stop && mkdir -p logs && { for q in \$(pgrep -f '^bash [s]core_loop[.]sh'); do readlink /proc/\$q/cwd; done | grep -q -x $H/$run || (CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); }" \
      && LOOPS[$label:$run]=1 && log "the score loop of $run runs on $label (GPU 0)"
  done
}
start_head() {  # worker run k
  local w=$1 run=$2 k=$3 b p g label R save m e seen csv final i   # i local: the main loop keeps its queue index (the bug of 15:25 UTC)
  read -r b p g label <<< "$(box_of "$w")"; R=$H/$run
  if [ "$w" = ak ] || [ "$w" = al ]; then
    timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$run" "$b" "$p" "$k" 2>&1 | tail -n 1 | sed "s/^/$(date -u +%FT%TZ) heads_ramp: /"
  fi
  save=$(xb "$b" "$p" "ls $R/checkpoints/ | grep -E '^${run}(_r[0-9]+)?_${k}k_optimizer\.pth\$' | sort -V | tail -n 1"); save=${save%_optimizer.pth}
  [ -n "$save" ] || { log "$run ${k}k: no whole save on $label: back to the queue"; return 1; }
  m=$(T=300 xb "$b" "$p" "md5sum $R/checkpoints/$save.pth" | cut -c1-32)
  e=$("$PY" -c "import boto3,sys; print(boto3.client('s3', region_name='us-west-2').head_object(Bucket='model.artifacts', Key=sys.argv[1])['ETag'].strip('\"'))" "manual/cf_runs/cf-513/$run/ckpt/$save.pth")
  [ -n "$m" ] && [ "$m" = "$e" ] || { log "$run ${k}k: the md5 of $save.pth on $label '$m', its S3 ETag '$e': back to the queue"; return 1; }
  log "$run ${k}k on $w: $save.pth md5 $m = its S3 ETag"
  csv=$R/heads/checkpoints/${save}_resblock_losses.csv; final=$R/heads/checkpoints/${save}_resblock_final.pth
  scp -q -P "$p" $O "$W/head_sampler.sh" "$b:$H/head_sampler.sh"
  xb "$b" "$p" "cd $R && mkdir -p logs heads && (setsid -f nohup bash $H/head_sampler.sh $R $k $csv $final $g >> logs/head_sampler.log 2>&1 < /dev/null) \
    && (STOPS=$k CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null)"
  seen=""; for i in $(seq 1 40); do
    seen=$(xb "$b" "$p" "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_${k}k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
  done
  [ "${seen#* steps of }" = "256 windows of 8192 values" ] || { log "$run ${k}k on $w: the head log says '${seen:-nothing in 10 min}'"; ev "HEAD PROBLEM $run ${k}k on $w: '${seen:-no line}'"; }
  (cd "$W" && BOX=$b PORT=$p RUN=$run LABEL=$label SHA=3c5e53e4 LABELS="b4 b4_c1024" SLEEP=240 \
    setsid -f nohup bash pull_head_v3.sh "$k" >> "$L/pull_head_${run}_${k}k_$label.log" 2>&1 < /dev/null)
  ( end=$(( $(date +%s) + 2400 ))
    until [ "$(xb "$b" "$p" "tail -n 1 $R/logs/head${k}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do
      [ "$(date +%s)" -lt "$end" ] || { ev "HEAD PROBLEM $run ${k}k on $w: fewer than 600 rows after 40 min"; exit 0; }; sleep 30; done
    mkdir -p "$L/head_${run}_${k}k"
    scp -q -P "$p" $O "$b:$R/logs/head${k}_rows.tsv" "$b:$R/logs/head${k}_gpu.csv" "$L/head_${run}_${k}k/"
    ev "HEAD START $(short "$run") ${k}k on $w ($label GPU $g): $seen; $(python3 "$W/head_rate.py" "$L/head_${run}_${k}k/head${k}_rows.tsv" "$L/head_${run}_${k}k/head${k}_gpu.csv" | paste -sd';')" ) &
  BUSY[$w]="$run:$k"
  return 0
}
start_p2x() {  # worker (aj0 or aj1)
  local w=$1 b p g label
  read -r b p g label <<< "$(box_of "$w")"
  scp -q -P "$p" $O "$W/p2x_resume_box.sh" "$b:$H/$P2/p2x_resume_box.sh" || return 1
  xb "$b" "$p" "cd $H/$P2 && rm -f score_stop heads/10k.done && CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid -f nohup bash p2x_resume_box.sh >> logs/p2x_resume.log 2>&1 < /dev/null" || return 1
  score_loops "$b" "$p" "$label" "$P2"
  (cd "$W" && BOX=$b PORT=$p RUN=$P2 LABEL=$label SHA=3c5e53e4 LABELS="b4 b4_c8192 b4_c1024" SLEEP=240 \
    setsid -f nohup bash pull_head_v3.sh 10 >> "$L/pull_head_${P2}_10k_resume_$label.log" 2>&1 < /dev/null)
  BUSY[$w]="$P2:10"; P2X=running
  ev "P2X START phase-2 10k head resumed from its 10k head save on $w ($label GPU $g)"
}
log "start: queue ${QUEUE[*]}; P2X $P2X"
while [ "${#QUEUE[@]}" -gt 0 ] || [ "${#BUSY[@]}" -gt 0 ] || [ "$P2X" != done ]; do
  if [ "${#BUSY[@]}" -gt 0 ] && credit_low && ! r1_ended; then stop_heads; BUSY=(); QUEUE=(); P2X=done; fi
  for w in $WORKERS; do
    if [ -n "${BUSY[$w]:-}" ]; then
      run=${BUSY[$w]%:*}; k=${BUSY[$w]#*:}; read -r b p g label <<< "$(box_of "$w")"
      if [ "$(xb "$b" "$p" "[ -s $H/$run/heads/${k}k.done ] && echo yes")" = yes ]; then
        ev "HEAD END $(short "$run") ${k}k on $w: $(xb "$b" "$p" "grep -h -E '^\[ *15000\]' $H/$run/logs/head_${k}k.log $H/$run/logs/head_10k_resume.log 2> /dev/null | tail -n 1 | cut -c1-90")"
        [ "$run" = "$P2" ] && P2X=done
        unset "BUSY[$w]"
      elif xb "$b" "$p" "grep -q '${k}k: HEAD FAILED' $H/$run/logs/follow_heads.log 2> /dev/null || grep -q 'HEAD FAILED' $H/$run/logs/p2x_resume.log 2> /dev/null"; then
        ev "HEAD FAILED $(short "$run") ${k}k on $w"; [ "$run" = "$P2" ] && P2X=done; unset "BUSY[$w]"
      fi
    fi
    [ -z "${BUSY[$w]:-}" ] || continue
    available "$w" || continue
    credit_low && continue
    read -r b p g label <<< "$(box_of "$w")"
    score_loops "$b" "$p" "$label"
    picked=""
    for i in "${!QUEUE[@]}"; do
      run=${QUEUE[$i]%:*}; k=${QUEUE[$i]#*:}
      in_s3 "$run" "$k" || continue
      if start_head "$w" "$run" "$k"; then picked=$i; break; fi
    done
    if [ -n "$picked" ]; then
      unset "QUEUE[$picked]"; QUEUE=("${QUEUE[@]}")
    elif [ "$P2X" = pending ] && [ "${w#aj}" != "$w" ] && [ "${#QUEUE[@]}" -eq 0 ]; then   # the phase-2 resume last (14:30 UTC)
      start_p2x "$w" || log "P2X: no start on $w"
    fi
  done
  sleep 60
done
log "end: all heads done"
