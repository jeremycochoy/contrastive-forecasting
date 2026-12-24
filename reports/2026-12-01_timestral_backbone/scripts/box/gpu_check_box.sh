#!/bin/bash
# The GPU check of cf#513 before the start of a run of 4,096 values (run brief of round 4; Sol, PR comment of
# round 6). It runs on the box, on its GPU: one training step of 256 rows of 4,096 values with the loss of the
# run, and one head step at the same time. Then it gives the peak of each process.
#   1. The head: train_head.py of the code folder on a save of 4,096 values (the align 2k save of the smoke run),
#      256 rows a step, the Hub stream with the token of the box.
#   2. When the head log gives its step 5: window_memory.py of the code folder (the step of train.py on random
#      walks of 4,096 values with no left padding, 256 rows, the fused attention kernels only), 1 warmup step and
#      2 steps.
#   3. The head must still run at the end of these steps: thus the 2 processes overlap. Then the head stops
#      (SIGTERM).
# gpu_peak_probe.py gives the peak of each process (nvidia-smi per process, with the CUDA context). A sampler
# gives the total GPU memory (nvidia-smi memory.used, with the other processes of the box) each 0.5 s. The last
# line of gpu_check.txt is "GPU CHECK: PASS" (the 2 processes overlap, end with no error, and the sum of their
# peaks fits the GPU) or "GPU CHECK: FAIL <the reason>". The token goes to no log. ROWS (default 256) sets the
# rows of the 2 steps: a test of the script with few rows can run next to a training.
#   [ROWS=256] bash gpu_check_box.sh <code folder> <align|contrastive> <head save> <out folder>
set -uo pipefail
CODE="${1:?}"; LOSS="${2:?}"; SAVE="${3:?}"; OUT="${4:?}"
TOKEN_FILE="${TOKEN_FILE:-/root/.cf513_hf_token}"
ROWS="${ROWS:-256}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/gpu_check.txt") 2>&1
log() { echo "$(date -u +%FT%TZ) $*"; }
apps() {  # the processes on the GPU: PID, MiB, command line
  nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | while IFS=', ' read -r pid mib; do
    echo "  $pid $mib MiB $(tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | cut -c1-150)"; done
}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "$TOKEN_FILE" ]; then HF_TOKEN=$(cat "$TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
PROBE=$CODE/scripts/gpu_peak_probe.py
MEM=$CODE/reports/2026-12-01_timestral_backbone/scripts/window_memory.py
log "GPU check: code $CODE, loss $LOSS, head save $SAVE, Hub token: $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
log "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
log "the processes on the GPU before the check:"; apps
(while :; do echo "$(date +%s.%N) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 0.5; done) \
  > "$OUT/gpu_total.txt" 2> /dev/null &
sampler=$!
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python3 "$CODE/train_head.py" --backbone "$SAVE" \
  --steps 3000 --batch-size "$ROWS" --log-every 5 --save-every 1000000 --save-dir "$OUT/head" > "$OUT/head.log" 2>&1 &
hpid=$!
python3 "$PROBE" --root-pid "$hpid" --gpu 0 --interval 0.5 --out "$OUT/head_peak.json" > /dev/null 2>&1 &
hprobe=$!
log "head: train_head.py --batch-size $ROWS, PID $hpid"
for _ in $(seq 1 900); do
  grep -q -E '^\[ *5\]' "$OUT/head.log" && break
  kill -0 "$hpid" 2> /dev/null || break
  sleep 1
done
reason=""
if grep -q -E '^\[ *5\]' "$OUT/head.log"; then
  log "head: $(grep -E '^\[ *5\]' "$OUT/head.log" | head -n 1)"
  log "training step: window_memory.py --window 4096 --batch-sizes $ROWS --loss $LOSS --steps 2 --kernel fused"
  t0=$(date +%s.%N)
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 "$MEM" --window 4096 --batch-sizes "$ROWS" \
    --loss "$LOSS" --steps 2 --kernel fused --out "$OUT/train_step.json" > "$OUT/train_step.log" 2>&1 &
  tpid=$!
  python3 "$PROBE" --root-pid "$tpid" --gpu 0 --interval 0.5 --out "$OUT/train_peak.json" > /dev/null 2>&1 &
  tprobe=$!
  wait "$tpid"; trc=$?
  t1=$(date +%s.%N)
  wait "$tprobe"
  if kill -0 "$hpid" 2> /dev/null; then head_alive=yes; else head_alive=no; fi
  log "training step: exit code $trc; head still runs at its end: $head_alive"
  log "training step: $(grep -m 1 '^{' "$OUT/train_step.log")"
  [ "$trc" = 0 ] || reason="$reason the training step ended with exit code $trc;"
  [ "$head_alive" = yes ] || reason="$reason the head ended before the end of the training step;"
else
  reason="the head gave no step 5;"
  t0=0; t1=0
fi
kill -TERM "$hpid" 2> /dev/null; wait "$hpid" 2> /dev/null; wait "$hprobe"
kill "$sampler" 2> /dev/null; wait "$sampler" 2> /dev/null
log "head: last step $(grep -E '^\[ *[0-9]+\]' "$OUT/head.log" | tail -n 1)"
grep -q -i -E "out of memory|Traceback" "$OUT/head.log" && reason="$reason the head log has an error;"
grep -q -i -E "out of memory|Traceback" "$OUT/train_step.log" 2> /dev/null && reason="$reason the training step log has an error;"
python3 - "$OUT" "$t0" "$t1" "$reason" "$ROWS" <<'PY'
import json, subprocess, sys
from pathlib import Path
out, t0, t1, reason, rows = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].strip(), sys.argv[5]
total = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split()[0])
peak = lambda name: json.loads((out / name).read_text())["peak_mib"] if (out / name).exists() else 0
train, head = peak("train_peak.json"), peak("head_peak.json")
row = next((json.loads(l) for l in (out / "train_step.log").read_text().splitlines() if l.startswith("{")), {}) \
    if (out / "train_step.log").exists() else {}
samples = [l.split() for l in (out / "gpu_total.txt").read_text().splitlines() if len(l.split()) == 2]
during = [int(m) for t, m in samples if t0 <= float(t) <= t1]
print(f"GPU total {total} MiB")
print(f"training step, {rows} rows of 4,096 values: peak of the process {train} MiB (nvidia-smi, with the CUDA context); "
      f"torch reserved {row.get('peak_reserved_mib', float('nan')):.0f} MiB, allocated "
      f"{row.get('peak_allocated_mib', float('nan')):.0f} MiB; {row.get('steps_per_s', float('nan')):.3f} steps/s "
      f"next to the head; finite loss: {row.get('finite')}")
print(f"head step, {rows} rows of 4,096 values: peak of the process {head} MiB (nvidia-smi, with the CUDA context)")
print(f"sum of the 2 peaks: {train + head} MiB of {total} MiB ({total - train - head} MiB free)")
if during:
    print(f"total GPU memory during the training step (all processes of the box): max {max(during)} MiB "
          f"({len(during)} samples)")
if not row.get("finite"):
    reason += " the training step gave no finite loss;"
if train == 0 or head == 0:
    reason += " a probe gave no peak;"
if train + head > total:
    reason += f" the sum of the peaks is above {total} MiB;"
print("GPU CHECK: " + ("PASS" if not reason else "FAIL " + reason.strip()))
PY
