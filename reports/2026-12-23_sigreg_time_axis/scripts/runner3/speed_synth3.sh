#!/bin/bash
# cf#528 run 3 (run_brief_r3.md, "The go"; speed_synth2.sh of run 2): the step rate and the peak GPU memory of the run-3 loss
# (--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1), beside the losses of run 2 (--teacher none
# --sigreg-h 0 --sigreg-batch 1) and run 1 (--teacher none --sigreg-t 1), on one GPU of cf-528b. Synthetic rows only (no data
# read, no --covariates: it needs real rows), the other FLAGS of run3.env, the code of the go commit 5271b73a. Each arm: 150 s, then SIGTERM; the log of train.py gives the rate, nvidia-smi the peak memory.
#   (on the box) G=0 bash speed_synth3.sh > /workspace/logs/speed_synth3.log 2>&1
set -uo pipefail
G=${G:-0}; C=/workspace/code_5271b73a; O=/workspace/smoke3; mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--arch timestral --query-tokens --rep-weight 0 --window 32768 --batch-size 64 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --log-every 100 --save-dir $O"
for arm in "run3:--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1" "run2:--teacher none --sigreg-h 0 --sigreg-batch 1" "run1:--teacher none --sigreg-t 1"; do
  name=${arm%%:*}; flags=${arm#*:}
  echo "$(date -u +%FT%TZ) start $name on GPU $G: $flags"
  ( cd "$C" && timeout -s TERM 150 python3 train.py $COMMON $flags --run-name "speed_$name" ) > "$O/speed_$name.log" 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2> /dev/null; do
    m=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1); [ "$m" -gt "$peak" ] && peak=$m; sleep 2
  done
  echo "$(date -u +%FT%TZ) end $name: peak GPU memory $peak MiB"; grep -E '^\[ *[0-9]+\] loss=' "$O/speed_$name.log" | tail -n 4
  grep -i -m 3 -E 'error|traceback|nan' "$O/speed_$name.log" | cut -c1-200
done
