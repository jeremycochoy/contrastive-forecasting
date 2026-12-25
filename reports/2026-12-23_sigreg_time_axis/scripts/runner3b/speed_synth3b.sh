#!/bin/bash
# cf#528 run 3b (run_brief_r3b.md, "The go"; speed_synth3.sh of run 3): the step rate and the peak GPU memory of the run-3b FLAGS
# (the code of the go commit 33e5df3d) beside those of run 3 (the same FLAGS on the run-3 code 5271b73a), on one GPU of cf-528d.
# The FLAGS of both arms: --teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1, with the default of
# --residual-variance of each code (0.72 and 0.73). Synthetic rows only (no data read, no --covariates: it needs real rows), the
# other FLAGS of run3b.env, as in speed_synth3.sh. Each arm: 150 s, then SIGTERM; the log of train.py gives the rate, nvidia-smi
# the peak memory. Run 3 on cf-528b (speed_synth3.sh, RTX PRO 6000): 7.95 steps/s, 6,811 MiB.
#   (on the box) G=0 bash speed_synth3b.sh > /workspace/logs/speed_synth3b.log 2>&1
set -uo pipefail
G=${G:-0}; O=/workspace/smoke3b; mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--arch timestral --query-tokens --rep-weight 0 --window 32768 --batch-size 64 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --log-every 100 --save-dir $O"
FLAGS3="--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1"
for arm in "run3b:/workspace/code_33e5df3d" "run3:/workspace/code_5271b73a"; do
  name=${arm%%:*}; C=${arm#*:}
  echo "$(date -u +%FT%TZ) start $name on GPU $G: code $C, $FLAGS3"
  ( cd "$C" && timeout -s TERM 150 python3 train.py $COMMON $FLAGS3 --run-name "speed_$name" ) > "$O/speed_$name.log" 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2> /dev/null; do
    m=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1); [ "$m" -gt "$peak" ] && peak=$m; sleep 2
  done
  echo "$(date -u +%FT%TZ) end $name: peak GPU memory $peak MiB"; grep -E '^\[ *[0-9]+\] loss=' "$O/speed_$name.log" | tail -n 4
  grep -i -m 3 -E 'error|traceback|nan' "$O/speed_$name.log" | cut -c1-200
done
