#!/bin/bash
# cf#528 (run_brief_r1.md; runs 2 and 3: run_brief_r2.md and run_brief_r3.md, the same queue): the GPU queue and the alarms of the run of this folder on cf-528b (2 GPUs). One job at a time on
# each GPU. The scripts of the jobs are those of [S64]: follow_heads.sh (the head of one stop: STOPS=<k>) and score_one.sh.
#   - GPU 0: the trainer (supervise.sh; start_box.sh starts it and writes logs/gpu0.job). GPU 0 is free when supervise.sh ends.
#   - While the trainer trains, GPU 1 takes, in this order: the score ts (context 32,768) of a done head; the head of the first
#     stop of 10 20 40 60 with a whole save; the other scores of a done head (the stops in order; ts_c8192, ts_c1024).
#     v2 (2026-12-23 20:05 UTC): the score ts before the next head, thus each stop gives its main score early. v1 gave all
#     the heads first. The sum of the GPU work does not change.
#   - After the 80k pair (the file stop of stop_at.sh, or the end of the trainer job, with an 80k save): the 80k head first, on
#     the first free GPU; then the 3 scores of 80k; then the other heads, then the other scores, in the order of the stops.
# The state is in files, thus a new start continues: heads/<k>k.done, eval/<k>k/<label>_<sha8>/end, and the claims
# logs/claims/<job> (a job starts one time; a failed job stays failed: the runner decides). A GPU is busy while the PID of
# logs/gpu<g>.job runs. Each minute: the alarms (an EMERGENCY save, a NaN in the losses CSV, a new start of the trainer, an
# out-of-memory line, no new CSV row for 10 min, a TCP connection of a job to another host). Each 10 min: a heartbeat line and
# a line of logs/net_check.log. The lines "EVENT ..." also go to logs/events.log. It ends after the trainer job, when no job
# runs and no job can start (QUEUE END).
#   cd <run folder> && setsid -f nohup bash jobs_box.sh >> logs/jobs_box.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
source "$R/score.env"
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
LABELS="ts ts_c8192 ts_c1024"; EARLY="10 20 40 60"; CSV=$R/checkpoints/${RUN}_losses.csv
SLEEP=${JOBS_SLEEP:-60}; AGE=${JOBS_AGE:-30}   # a test can give shorter times
mkdir -p "$R/logs/claims" "$R/heads"
log() { echo "$(date -u +%FT%TZ) jobs: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$R/logs/events.log"; log "EVENT $*"; }
save_of() {  # the whole save of stop $1 (the newest start), or nothing (follow_heads.sh)
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
job_pid() { [ -s "$R/logs/gpu$1.job" ] && awk '{print $NF}' "$R/logs/gpu$1.job"; }
busy() { local p; p=$(job_pid "$1"); [ -n "$p" ] && kill -0 "$p" 2> /dev/null; }
trainer_on() { [ "$(awk '{print $1}' "$R/logs/gpu0.job" 2> /dev/null)" = trainer ] && busy 0; }
claim() { [ -e "$R/logs/claims/$1" ] && return 1; echo "$(date -u +%FT%TZ) GPU $2" > "$R/logs/claims/$1"; }
start_head() {  # k gpu
  local k=$1 g=$2 save
  [ -s "$R/heads/${k}k.done" ] && return 1
  save=$(save_of "$k"); [ -n "$save" ] || return 1
  # the trainer writes the pair: 30 s. The 80k pair after the file stop: stop_at.sh wrote it after both files loaded.
  if [ "$k" != 80 ] || ! after_80; then
    [ $(( $(date +%s) - $(stat -c %Y "${save%.pth}_optimizer.pth") )) -ge "$AGE" ] || return 1
  fi
  claim "head_${k}k" "$g" || return 1
  ( cd "$R" && STOPS=$k CUDA_VISIBLE_DEVICES=$g exec bash follow_heads.sh >> "$R/logs/follow_heads.log" 2>&1 < /dev/null ) &
  echo "head $k - $!" > "$R/logs/gpu$g.job"
  ev "HEAD START ${k}k on GPU $g: $(basename "$save") (follow_heads.sh, pid $!)"
}
start_score() {  # k label gpu
  local k=$1 lab=$2 g=$3
  [ -s "$R/heads/${k}k.done" ] || return 1
  claim "score_${k}k_$lab" "$g" || return 1
  ( cd "$R" && CUDA_VISIBLE_DEVICES=$g exec bash score_one.sh "$k" "$lab" >> "$R/logs/score_loop.log" 2>&1 < /dev/null ) &
  echo "score $k $lab $!" > "$R/logs/gpu$g.job"
  ev "SCORE START ${k}k $lab on GPU $g (score_one.sh, pid $!)"
}
after_80() {  # 0 after the 80k pair: the file stop with an 80k save, or the end of the trainer job with an 80k save
  { [ -e "$R/stop" ] || [ -s "$R/logs/gpu0.last" ]; } && [ -n "$(save_of 80)" ]
}
open_left() {  # 0 when a job can still start: a save of a stop with no head claim, or a done head with a score with no claim
  local k lab
  for k in $EARLY 80; do
    [ -n "$(save_of "$k")" ] && [ ! -s "$R/heads/${k}k.done" ] && [ ! -e "$R/logs/claims/head_${k}k" ] && return 0
    if [ -s "$R/heads/${k}k.done" ]; then for lab in $LABELS; do [ -e "$R/logs/claims/score_${k}k_$lab" ] || return 0; done; fi
  done
  return 1
}
pick() {  # GPU $1 is free: start the first open job of the order of the brief; 1 when no job fits
  local g=$1 k lab
  if after_80; then
    start_head 80 "$g" && return 0
    for lab in $LABELS; do start_score 80 "$lab" "$g" && return 0; done
  fi
  for k in $EARLY; do start_score "$k" ts "$g" && return 0; done   # v2: the context-32,768 score of a done head first
  for k in $EARLY; do start_head "$k" "$g" && return 0; done
  for k in $EARLY 80; do for lab in $LABELS; do start_score "$k" "$lab" "$g" && return 0; done; done
  return 1
}
ended() {  # GPU $1: the job of logs/gpu$1.job has ended: its event, then the file goes to logs/gpu$1.last
  local g=$1 kind k lab p s
  read -r kind k lab p < "$R/logs/gpu$g.job"
  case $kind in
    trainer) ev "TRAINER END on GPU $g: $(tail -n 2 "$R/logs/supervise.log" | paste -sd'|')" ;;
    head)
      if [ -s "$R/heads/${k}k.done" ]; then
        ev "HEAD END ${k}k on GPU $g: $(grep -h -E '^\[ *15000\]' "$R/logs/head_${k}k.log" 2> /dev/null | tail -n 1 | cut -c1-90)"
      else ev "HEAD FAILED ${k}k on GPU $g: $(tail -n 2 "$R/logs/head_${k}k.log" 2> /dev/null | paste -sd'|' | cut -c1-300)"; fi ;;
    score)
      s=$R/eval/${k}k/${lab}_$SHA
      if [ "$(cat "$s/end" 2> /dev/null)" = ok ]; then
        ev "SCORE END ${k}k $lab on GPU $g: $(grep -E '^GM-(MASE|CRPS) \(97 configs\)' "$s/gift_eval_results/summary.txt" | paste -sd' ')"
      else ev "SCORE FAILED ${k}k $lab on GPU $g: end '$(cat "$s/end" 2> /dev/null)'"; fi ;;
  esac
  mv "$R/logs/gpu$g.job" "$R/logs/gpu$g.last"
}
alarms() {  # each minute
  local f n
  for f in "$R"/checkpoints/*EMERGENCY*; do
    [ -e "$f" ] && [ ! -e "$R/logs/claims/alarm_$(basename "$f")" ] && touch "$R/logs/claims/alarm_$(basename "$f")" \
      && ev "ALARM NAN: an EMERGENCY save $(basename "$f"): $(grep -h -m 1 -E '^step [0-9]+: ' "$R/logs/train.log" | cut -c1-200)"
  done
  if [ -s "$CSV" ] && [ ! -e "$R/logs/claims/alarm_csv_nan" ] && tail -n 50 "$CSV" | grep -q -i -E '(^|,)(nan|inf|-inf)(,|$)'; then
    touch "$R/logs/claims/alarm_csv_nan"; ev "ALARM NAN: a nan or inf value in the last 50 rows of the losses CSV: $(tail -n 50 "$CSV" | grep -i -m 1 -E '(nan|inf)' | cut -c1-200)"
  fi
  n=$(grep -c -E 'supervise: start [0-9]+ of' "$R/logs/supervise.log" 2> /dev/null); n=${n:-0}
  if [ "$n" -gt "${STARTS:-1}" ]; then STARTS=$n; ev "ALARM TRAINER RESTART: $(grep -E 'supervise: (start|the trainer ended)' "$R/logs/supervise.log" | tail -n 2 | paste -sd'|')"; fi
  if [ ! -e "$R/logs/claims/alarm_oom" ] && grep -q -i 'out of memory' "$R/logs/train.log" "$R"/logs/head_*k.log 2> /dev/null; then
    touch "$R/logs/claims/alarm_oom"; ev "ALARM OOM: $(grep -i -m 1 -H 'out of memory' "$R/logs/train.log" "$R"/logs/head_*k.log 2> /dev/null | cut -c1-240)"
  fi
  if trainer_on && [ -s "$CSV" ] && [ $(( $(date +%s) - $(stat -c %Y "$CSV") )) -ge 600 ] && [ ! -e "$R/logs/claims/alarm_stall_$(wc -l < "$CSV")" ]; then
    touch "$R/logs/claims/alarm_stall_$(wc -l < "$CSV")"; ev "ALARM STALL: no new row in the losses CSV for 10 min (last step $(tail -n 1 "$CSV" | cut -d, -f1))"
  fi
}
net_check() {  # the TCP peers on other hosts of the python3 jobs of this folder (the brief: no process reads the Hub)
  local pids line
  pids=$(pgrep -f 'python3 .*/(train|train_head|score)[.]py ' | paste -sd' ')
  if [ -z "$pids" ]; then echo "$(date -u +%FT%TZ) no python3 job" >> "$R/logs/net_check.log"; return 0; fi
  line=$(python3 "$R/net_peers.py" $pids)
  echo "$(date -u +%FT%TZ) the python3 jobs (train.py, train_head.py, score.py) and their TCP peers on other hosts: $line" >> "$R/logs/net_check.log"
  if tr ' ' '\n' <<< "$line" | grep -q -v -E '^[0-9]+:(none|gone)$' && [ ! -e "$R/logs/claims/alarm_net" ]; then
    touch "$R/logs/claims/alarm_net"; ev "ALARM NET: a job has a TCP connection to another host: $line"
  fi
}
heartbeat() {
  local step rate use
  step=$(tail -n 1 "$CSV" 2> /dev/null | cut -d, -f1)
  rate=$(grep -E '^\[ *[0-9]+\] loss=' "$R/logs/train.log" 2> /dev/null | tail -n 1 | grep -o -E '[0-9.]+ steps/s')
  use=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ')
  log "heartbeat: trainer step ${step:-none} (${rate:-no rate}); GPU index,use %,MiB: $use; GPU 0: $(cat "$R/logs/gpu0.job" 2> /dev/null || echo free); GPU 1: $(cat "$R/logs/gpu1.job" 2> /dev/null || echo free)"
}
log "start: $RUN, score code $SHA, stops $EARLY 80, labels $LABELS"
STARTS=$(grep -c -E 'supervise: start [0-9]+ of' "$R/logs/supervise.log" 2> /dev/null); STARTS=${STARTS:-1}; [ "$STARTS" -ge 1 ] || STARTS=1
i=0
while :; do
  for g in 0 1; do
    [ -s "$R/logs/gpu$g.job" ] && ! busy "$g" && ended "$g"
  done
  for g in 0 1; do
    [ -s "$R/logs/gpu$g.job" ] && continue
    if [ "$g" = 0 ] && [ ! -e "$R/stop" ] && [ ! -s "$R/logs/gpu0.last" ]; then continue; fi   # the trainer has not started
    pick "$g" || true
  done
  alarms
  [ $(( i % 10 )) = 0 ] && { heartbeat; net_check; }
  if ! busy 0 && ! busy 1 && [ ! -s "$R/logs/gpu0.job" ] && [ ! -s "$R/logs/gpu1.job" ] && ! open_left; then
    if [ -s "$R/logs/gpu0.last" ]; then
      ev "QUEUE END: no job runs and no job can start. Heads done: $(ls "$R"/heads/*k.done 2> /dev/null | xargs -r -n 1 basename | paste -sd' '); scores ok: $(grep -l -x ok "$R"/eval/*k/*_"$SHA"/end 2> /dev/null | wc -l) of 15"
      exit 0
    fi
  fi
  i=$((i + 1)); sleep "$SLEEP"
done
