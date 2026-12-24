#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): elisa_jobs.sh of [C] + L_rep for a small run, copied into its run folder as
# elisa_jobs.sh. It waits for the end of the trainer of this run folder (the file stop of stop_at.sh, and no trainer
# process) and for the file heads.go of the run folder (the runner writes it when the heads can run on GPU 0: alone, or
# beside the trainer of the other small run when the sum of the peaks stays under 23 GB). Then it runs one job at a time on
# GPU 0. For each stop of ORDER (80 10 20 40 60): the head (train_head.py of HEAD_CODE through head_lookahead.py, with the
# memory log head_memlog.py, --backbone <the whole save of the stop> --head resblock HEAD_FLAGS; 3 tries, a later try
# resumes from the newest numbered head save; heads/<k>k.done), then its 3 scores (score_one.sh: ts, ts_c8192, ts_c1024,
# the Timestral decode). head_sampler.sh of w32k_c_rep1c samples each head. The lines "EVENT ..." mark the events of the
# brief. With an EMERGENCY save, or with no 80k save after the end of the trainer: no head, end (the runner decides).
#   cd <run folder> && setsid -f nohup bash elisa_jobs.sh >> logs/elisa_jobs.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run.env"
source "$R/score.env"
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
ORDER="${ORDER:-80 10 20 40 60}"
LABELS="${LABELS:-ts ts_c8192 ts_c1024}"
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
log() { echo "$(date -u +%FT%TZ) jobs: $*"; }
save_of() {  # the whole save of stop $1 (the newest start), or nothing
  local k=$1 f
  for f in $(ls -r "$R"/checkpoints/"$RUN"_r[0-9]*_"$k"k_optimizer.pth 2> /dev/null) "$R/checkpoints/${RUN}_${k}k_optimizer.pth"; do
    [ -e "$f" ] && { echo "${f%_optimizer.pth}.pth"; return; }
  done
}
trainer_alive() { local p; p=$(cat "$R/trainer.pid" 2> /dev/null); [ -n "$p" ] && kill -0 "$p" 2> /dev/null; }
log "start: $RUN, order $ORDER, labels $LABELS (score code $SHA), GPU $CUDA_VISIBLE_DEVICES; wait for the end of the trainer"
until [ -e "$R/stop" ] && ! trainer_alive; do
  ls "$R"/checkpoints/*EMERGENCY* > /dev/null 2>&1 && { log "an EMERGENCY save: no head, end"; exit 1; }
  sleep 60
done
log "the trainer ended (stop file, no trainer process); wait for the file heads.go"
until [ -e "$R/heads.go" ]; do sleep 60; done
log "heads.go: $(cat "$R/heads.go" 2> /dev/null | head -n 1)"
[ -n "$(save_of 80)" ] || { log "no 80k save: no head, end (the runner decides)"; exit 1; }
sleep 60   # supervise.sh ends, and the GPU memory of the trainer goes free
for k in $ORDER; do
  save=$(save_of "$k")
  [ -n "$save" ] || { log "${k}k: no whole save: skip"; continue; }
  name=$(basename "$save" .pth)
  if [ ! -s "$R/heads/${k}k.done" ]; then
    log "EVENT HEAD START ${k}k: train_head.py --backbone $save --head resblock $HEAD_FLAGS (look-ahead $HEAD_LOOKAHEAD)"
    head=""
    for t in 1 2 3; do
      res=()
      if [ "$t" -gt 1 ]; then
        last=$(ls "$R"/heads/checkpoints/"$name"_resblock*_[0-9]*k_optimizer.pth 2> /dev/null \
          | sed -E 's/^(.*_([0-9]+)k_optimizer\.pth)$/\2 \1/' | sort -n | tail -n 1 | cut -d' ' -f2)
        [ -n "$last" ] && res=(--resume "${last%_optimizer.pth}.pth")
      fi
      before=$(ls "$R"/heads/checkpoints/"$name"_resblock*_losses.csv 2> /dev/null | wc -l)
      log "${k}k: try $t: train_head.py --backbone $save --head resblock $HEAD_FLAGS ${res[*]+${res[*]}}"
      (cd "$R/heads" && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN && \
        { [ -s "${HF_TOKEN_FILE:-/nonexistent}" ] && export HF_TOKEN="$(cat "$HF_TOKEN_FILE")" HUGGING_FACE_HUB_TOKEN="$(cat "$HF_TOKEN_FILE")"; true; } && \
        OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS HEAD_LOOKAHEAD=$HEAD_LOOKAHEAD \
        python3 "$R/head_lookahead.py" "$HEAD_CODE/train_head.py" --backbone "$save" --head resblock $HEAD_FLAGS \
        ${res[@]+"${res[@]}"} >> "$R/logs/head_${k}k.log" 2>&1) &
      hp=$!
      sleep 90
      csv=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_losses.csv 2> /dev/null | head -n 1)
      final_guess="${csv%_losses.csv}_final.pth"
      [ -n "$csv" ] && setsid -f nohup bash "$W/head_sampler.sh" "$R" "$k" "$csv" "$final_guess" 0 >> "$R/logs/head_sampler.log" 2>&1 < /dev/null
      wait "$hp"
      log "${k}k: try $t: exit code $?"
      touch "$R/heads/${k}k.sampler_stop"; sleep 35; rm -f "$R/heads/${k}k.sampler_stop"
      head=$(ls -t "$R"/heads/checkpoints/"$name"_resblock*_final.pth 2> /dev/null | grep -v _optimizer | head -n 1)
      [ -n "$head" ] && break
    done
    [ -n "$head" ] || { log "EVENT HEAD FAILED ${k}k after 3 tries"; continue; }
    printf 'save %s\nhead %s\n' "$save" "$head" > "$R/heads/${k}k.tmp" && mv "$R/heads/${k}k.tmp" "$R/heads/${k}k.done"
    log "EVENT HEAD DONE ${k}k: $head"
  fi
  for lab in $LABELS; do
    [ "$(cat "$R/eval/${k}k/${lab}_$SHA/end" 2> /dev/null)" = ok ] && continue
    bash "$R/score_one.sh" "$k" "$lab" >> "$R/logs/score_loop.log" 2>&1
  done
  line=""
  for lab in $LABELS; do
    s="$R/eval/${k}k/${lab}_$SHA/gift_eval_results/summary.txt"
    m=$(grep -m 1 -E '^GM-MASE \(97 configs\)' "$s" 2> /dev/null | awk '{print $NF}'); c=$(grep -m 1 -E '^GM-CRPS \(97 configs\)' "$s" 2> /dev/null | awk '{print $NF}')
    line="$line $lab ${m:-n/a} / ${c:-n/a};"
  done
  log "EVENT STOP ${k}k COMPLETE:$line"
done
log "end: all stops"
