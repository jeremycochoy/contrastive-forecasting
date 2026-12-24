#!/bin/bash
# The head test of cf-513p (cf#513, run_synth_only_brief.md, step 4: does a head fit beside the trainer?), on the box,
# while the trainer of timestral_w8192_align_rep1c_synth runs. It trains the resblock head of train_head.py (the
# defaults of follow_heads.sh) on the test save of step 250 (test300/), in headtest/, for at most MAX_S seconds. Each
# second it samples the GPU memory. It stops the head at once when the memory passes LIMIT MiB, so that the trainer
# keeps its room. The end prints the peak memory, the last head log line, and the steps/s of the trainer before and
# during the head (train.log of the run).
#   [MAX_S=420] [LIMIT=47500] bash headtest_box.sh
set -uo pipefail
H=/workspace/cf513; RUN=timestral_w8192_align_rep1c_synth; T=$H/headtest; MAX_S="${MAX_S:-420}"; LIMIT="${LIMIT:-47500}"
source "$H/$RUN/run.env"
SAVE=$H/test300/checkpoints/${RUN}_test300_0k.pth
mkdir -p "$T" && cd "$T" || exit 2
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
before=$(grep -E '^\[' "$H/$RUN/logs/train.log" | tail -n 1)
echo "$(date -u +%FT%TZ) head test: train_head.py --backbone $SAVE --head resblock (threads $HEAD_THREADS), limit $LIMIT MiB"
echo "the trainer before the head: $before"
OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS \
  python3 "$CODE/train_head.py" --backbone "$SAVE" --head resblock > "$T/head.log" 2>&1 &
pid=$!; peak=0; s=0; why="the time limit"
while kill -0 "$pid" 2> /dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ "$m" -gt "$peak" ] && peak=$m
  if [ "$m" -gt "$LIMIT" ]; then why="the memory limit ($m MiB)"; kill -KILL "$pid"; break; fi
  s=$((s + 1)); [ "$s" -ge "$MAX_S" ] && { kill -TERM "$pid"; sleep 5; kill -KILL "$pid" 2> /dev/null; break; }
  sleep 1
done
wait "$pid" 2> /dev/null
echo "$(date -u +%FT%TZ) head stopped after $s s by $why; peak GPU memory with the trainer: $peak MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) MiB"
echo "the last head log lines:"; grep -E '^\[|step|Traceback|Error|memory' "$T/head.log" | tail -n 3
echo "the trainer during the head (the log lines after the head start):"; grep -E '^\[' "$H/$RUN/logs/train.log" | tail -n 4
echo "the trainer alive: $(kill -0 "$(cat "$H/$RUN/trainer.pid")" 2> /dev/null && echo yes || echo NO)"
