#!/bin/bash
# The switch of the run of this folder to the fast code (cf#513, run brief round 5). run_fast.env gives SWITCH_K,
# CODE (new) and OLD_CODE. The steps:
#   1. Wait for the save of SWITCH_K: the backbone and its optimizer file both load on the CPU.
#   2. Write the file stop (supervise.sh then starts no trainer) and send SIGTERM to the trainer of trainer.pid
#      (SIGKILL after 60 s). Wait for the end of the old supervise.sh (PID $1). stop_at.sh (the 100k stop) runs on.
#   3. Parity at 256 rows from the save, on the batch of switch/batch_256x4096.pt (parity_update.py): the old code in
#      bf16, the new code, the old code in fp32. While heads/hold exists, follow_heads_fast.sh starts no head.
#   4. Remove heads/hold. With a head on the box: wait until its GPU memory is 8,000 MiB or more (at most 600 s).
#      With no head (the switch save is not a stop): start a probe head of the new code on the switch save
#      (train_head.py --steps 3000 --log-every 5, the Hub token of the box, no save), and wait for its step 5. The
#      probe head stops after the benchmark (SIGTERM); its log and its peak stay in switch/.
#   5. Benchmark in turns at 256 rows of 4,096 values (bench_step.py, a fixed batch): old, new, old, new, each with
#      gpu_peak_probe.py (the peak of the process with the CUDA context; the new code starts cold).
#   6. Write switch/checks_done. The resume (supervise_fast.sh) is a separate start, after a read of the checks.
# Round 5 of cf#513: a copy of switch_at.sh with the probe head of step 4.
#   cd <run folder> && setsid -f nohup bash switch_at_probe.sh <old supervise.sh PID> >> logs/switch.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/run_fast.env"
OLD_SUP="${1:?the PID of the old supervise.sh}"
S=/workspace/cf513/switch
OUT="$R/switch"; mkdir -p "$OUT"
SPEED="$CODE/reports/2026-12-01_timestral_backbone/scripts/speed"
PROBE="$CODE/scripts/gpu_peak_probe.py"
LOSS=align; case "$FLAGS" in *"--loss contrastive"*) LOSS=contrastive;; esac
log() { echo "$(date -u +%FT%TZ) switch: $*"; }
apps() { nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader | paste -sd' '; }
heads_on() { pgrep -f 'python3 .*/[t]rain_head[.]py ' > /dev/null && echo yes || echo no; }
log "start: $RUN, switch after the ${SWITCH_K}k save, loss $LOSS, old code $OLD_CODE, new code $CODE"
# 1. the save
bb=""
while [ -z "$bb" ]; do
  for opt in "$R"/checkpoints/"$RUN"_"$SWITCH_K"k_optimizer.pth "$R"/checkpoints/"$RUN"_r[0-9]*_"$SWITCH_K"k_optimizer.pth; do
    [ -e "$opt" ] || continue
    sleep 20   # the trainer writes the optimizer file after the backbone: let it end
    if OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print('step', s['step'], 'hf_rows', s['hf_rows_consumed'], 'synth_rows', s['synth_rows_consumed'])" "${opt%_optimizer.pth}.pth" "$opt" > "$OUT/save_check.txt" 2>&1; then
      bb="${opt%_optimizer.pth}.pth"; break
    fi
  done
  [ -n "$bb" ] || sleep 10
done
log "$(basename "$bb") and its optimizer file load: $(cat "$OUT/save_check.txt")"
# 2. the stop
touch "$R/stop"
pid=$(cat "$R/trainer.pid")
log "stop file written, SIGTERM to the trainer $pid (last log line: $(grep -E '^\[ *[0-9]+\]' "$R/logs/train.log" | tail -n 1))"
kill -TERM "$pid"
for _ in $(seq 1 60); do kill -0 "$pid" 2> /dev/null || break; sleep 1; done
kill -0 "$pid" 2> /dev/null && { log "the trainer runs after 60 s: SIGKILL"; kill -KILL "$pid"; }
for _ in $(seq 1 120); do kill -0 "$OLD_SUP" 2> /dev/null || break; sleep 1; done
if kill -0 "$OLD_SUP" 2> /dev/null; then log "WARNING: the old supervise.sh $OLD_SUP still runs"; else log "the old supervise.sh $OLD_SUP ended"; fi
printf 'switch_save %s\nswitch_step %s\nold_code %s\nnew_code %s\nstopped_utc %s\n' "$bb" \
  "$(sed -n 's/^step \([0-9]*\).*/\1/p' "$OUT/save_check.txt")" "$OLD_CODE" "$CODE" "$(date -u +%FT%TZ)" > "$OUT/switch.txt"
log "GPU after the stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); processes: $(apps)"
# 3. parity
cd "$OUT" || exit 2
for v in "old_bf16 $OLD_CODE" "new $CODE" "old_fp32 $OLD_CODE fp32"; do
  set -- $v
  prec=(); [ -n "${3:-}" ] && prec=(--precision "$3")
  log "parity: $1 ($2 ${3:-}), head: $(heads_on)"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 "$S/parity_update.py" --code "$2" --batch-file "$S/batch_256x4096.pt" \
    --rows 256 --loss "$LOSS" --backbone "$bb" ${prec[@]+"${prec[@]}"} --out "$OUT/parity_$1.pt" > "$OUT/parity_$1.log" 2>&1 &
  wpid=$!
  python3 "$PROBE" --root-pid "$wpid" --gpu 0 --interval 0.5 --out "$OUT/parity_$1_peak.json" > /dev/null 2>&1 &
  qpid=$!
  wait "$wpid"; rc=$?; wait "$qpid"
  log "parity: $1 exit code $rc: $(tail -n 1 "$OUT/parity_$1.log" | cut -c1-300)"
done
for pair in "old_bf16 new" "old_fp32 old_bf16" "old_fp32 new"; do
  set -- $pair
  [ -s "$OUT/parity_$1.pt" ] && [ -s "$OUT/parity_$2.pt" ] || continue
  python3 "$S/parity_update.py" --compare "$OUT/parity_$1.pt" "$OUT/parity_$2.pt" > "$OUT/compare_$1_$2.txt" 2>&1
done
log "parity done"
# 4. the head
rm -f "$R/heads/hold"
log "heads/hold removed"
hp=""; probe_pid=""
if [ "$(heads_on)" = yes ]; then
  for _ in $(seq 1 120); do
    hp=$(pgrep -f 'python3 .*/[t]rain_head[.]py ' | head -n 1)
    if [ -n "$hp" ]; then
      m=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | awk -F', ' -v p="$hp" '$1==p{print $2}')
      [ "${m:-0}" -ge 8000 ] && break
    fi
    sleep 5
  done
else
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
  log "no head on the box: probe head of the new code on $(basename "$bb") (Hub token: $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no))"
  OMP_NUM_THREADS=$HEAD_THREADS MKL_NUM_THREADS=$HEAD_THREADS OPENBLAS_NUM_THREADS=$HEAD_THREADS python3 "$CODE/train_head.py" \
    --backbone "$bb" --head resblock --steps 3000 --log-every 5 --save-every 1000000 --save-dir "$OUT/probe_head" \
    > "$OUT/probe_head.log" 2>&1 &
  probe_pid=$!
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  python3 "$PROBE" --root-pid "$probe_pid" --gpu 0 --interval 0.5 --out "$OUT/probe_head_peak.json" > /dev/null 2>&1 &
  hprobe=$!
  for _ in $(seq 1 900); do
    grep -q -E '^\[ *5\]' "$OUT/probe_head.log" && break
    kill -0 "$probe_pid" 2> /dev/null || break
    sleep 1
  done
  log "probe head: $(grep -E '^\[ *5\]' "$OUT/probe_head.log" | head -n 1 || echo 'NO STEP 5')"
  hp=$probe_pid
fi
log "head before the benchmark: PID ${hp:-none}; processes: $(apps)"
# 5. benchmark in turns
for v in "old1 $OLD_CODE" "new1 $CODE" "old2 $OLD_CODE" "new2 $CODE"; do
  set -- $v
  log "bench: $1 ($2), head: $(heads_on)"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 "$SPEED/bench_step.py" --code "$2" --batch-size 256 --loss "$LOSS" \
    --steps 20 --skip 5 --data fixed --batch-file "$S/batch_256x4096.pt" --label "$1" --out "$OUT/bench.jsonl" \
    > "$OUT/bench_$1.log" 2>&1 &
  wpid=$!
  python3 "$PROBE" --root-pid "$wpid" --gpu 0 --interval 0.5 --out "$OUT/bench_$1_peak.json" > /dev/null 2>&1 &
  qpid=$!
  wait "$wpid"; rc=$?; wait "$qpid"
  log "bench: $1 exit code $rc: $(tail -n 1 "$OUT/bench_$1.log" | cut -c1-400); peak $(cut -c1-80 "$OUT/bench_$1_peak.json" 2> /dev/null); head: $(heads_on)"
done
log "GPU after the benchmark: $(apps)"
if [ -n "$probe_pid" ]; then
  log "probe head: last step $(grep -E '^\[ *[0-9]+\]' "$OUT/probe_head.log" | tail -n 1); SIGTERM to $probe_pid"
  kill -TERM "$probe_pid" 2> /dev/null; wait "$probe_pid" 2> /dev/null; wait "$hprobe"
  rm -rf "$OUT/probe_head"
  log "probe head: peak $(cut -c1-80 "$OUT/probe_head_peak.json" 2> /dev/null)"
fi
date -u +%FT%TZ > "$OUT/checks_done"
log "checks done: read them, then start supervise_fast.sh"
