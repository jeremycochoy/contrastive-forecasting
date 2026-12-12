#!/bin/bash
# The 300-step test of timestral_w8192_align_rep1c_synth on cf-513p (cf#513, run_synth_only_brief.md, step 3), on the
# box. It runs the real command of run.env (the run name with _test300, its saves in /workspace/cf513/test300, and
# --log-every 50 for more speed lines) and stops it after the train.log line of step 300. Each second it samples the
# GPU memory and the GPU use (nvidia-smi), and each 5 s the CPU use of the trainer (/proc/<pid>/stat, % of one CPU) and of the box
# (/proc/stat). The end prints the peak GPU memory, the steps/s of each log line, and the mean GPU use and CPU use
# after the first log line (the first line holds the compile time).
#   bash test300_box.sh   (on the box, after setup_box.sh; about 10 minutes)
set -uo pipefail
H=/workspace/cf513; RUN=timestral_w8192_align_rep1c_synth; T=$H/test300
source "$H/$RUN/run.env"
mkdir -p "$T" && cd "$T" || exit 2
export OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS OPENBLAS_NUM_THREADS=$TRAIN_THREADS
flags=${FLAGS/--run-name $RUN/--run-name ${RUN}_test300}
echo "$(date -u +%FT%TZ) test: python3 $CODE/train.py $flags --save-dir $T/checkpoints --log-every 50 (threads $TRAIN_THREADS)"
python3 "$CODE/train.py" $flags --save-dir "$T/checkpoints" --log-every 50 > "$T/train.log" 2>&1 &
pid=$!
cpu_box() { awk '/^cpu /{printf "%.0f %.0f\n", $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }   # no exponent form
cpu_pid() { awk '{print $14 + $15}' "/proc/$pid/stat" 2> /dev/null || echo 0; }   # clock ticks of the trainer
tick=$(getconf CLK_TCK)
: > "$T/gpu.txt"; : > "$T/cpu.txt"; t1st=0
read -r b0 t0 < <(cpu_box); p0=$(cpu_pid); s0=$(date +%s.%N); i=0
while kill -0 "$pid" 2> /dev/null; do
  now=$(date +%s)
  echo "$now $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" >> "$T/gpu.txt"
  [ "$t1st" = 0 ] && grep -q -E '^\[' "$T/train.log" && t1st=$now
  i=$((i + 1))
  if [ $((i % 5)) = 0 ]; then
    read -r b1 t1 < <(cpu_box); p1=$(cpu_pid); s1=$(date +%s.%N)
    echo "$now $(awk -v a=$((p1 - p0)) -v w="$(echo "$s1 - $s0" | awk '{print $1 - $3}')" -v k="$tick" 'BEGIN {printf "%.0f", 100 * a / k / w}') $(awk -v a=$((b1 - b0)) -v b=$((t1 - t0)) 'BEGIN {printf "%.1f", (b ? 100 * a / b : 0)}')" >> "$T/cpu.txt"
    b0=$b1; t0=$t1; p0=$p1; s0=$s1
  fi
  if grep -q -E '^\[ *300\]' "$T/train.log"; then kill -TERM "$pid"; sleep 10; kill -KILL "$pid" 2> /dev/null; break; fi
  if [ "$i" -gt 1500 ]; then echo "ABORT: no step 300 after 25 min"; kill -KILL "$pid"; break; fi
  sleep 1
done
wait "$pid" 2> /dev/null
echo "train.log (the speed lines, and the error lines):"
grep -E '^\[|Traceback|Error|out of memory' "$T/train.log" | head -n 20
python3 - "$T" "$t1st" <<'PY'
import re
import sys

t, t1st = sys.argv[1], int(sys.argv[2])
gpu = [line.split() for line in open(t + "/gpu.txt") if line.strip()]
mem = [int(g[1].split(",")[0]) for g in gpu]
print("peak GPU memory %d MiB (nvidia-smi, %d samples 1 s apart)" % (max(mem), len(mem)))
lines = re.findall(r"^\[ *(\d+)\] .*? ([0-9.]+) steps/s .*?step=(\d+)ms", open(t + "/train.log", errors="replace").read(),
                   re.M)
print("each log line (step: steps/s, ms of a step): " + ", ".join("%s: %s, %s ms" % x for x in lines))
use = [int(g[1].split(",")[1]) for g in gpu if t1st and int(g[0]) >= t1st]
print("after the first log line: mean GPU use %.0f %% (%d samples)" % (sum(use) / max(len(use), 1), len(use)))
cpu = [c.split() for c in open(t + "/cpu.txt") if c.strip()]
cpu = [c for c in cpu if t1st and int(c[0]) >= t1st]
if cpu:
    print("after the first log line: mean CPU use of the trainer %.0f %% of one CPU, of the box %.1f %% of all CPUs" % (
        sum(float(c[1]) for c in cpu) / len(cpu), sum(float(c[2]) for c in cpu) / len(cpu)))
PY
echo "$(date -u +%FT%TZ) test end"
