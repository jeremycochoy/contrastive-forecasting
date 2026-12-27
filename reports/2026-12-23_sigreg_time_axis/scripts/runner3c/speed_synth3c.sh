#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md, "Before the trainer starts"; speed_synth3b.sh of run 3b): the step rate and the peak GPU
# memory of the run-3c FLAGS (the code of the go commit c9239c99, --sigreg-h-sphere true) beside those of run 3b (the run-3b
# FLAGS on the run-3b code 33e5df3d), on one GPU of cf-528d. Synthetic rows only (no data read, no --covariates: it needs real
# rows), the other FLAGS of run3c.env, as in speed_synth3b.sh. Each arm: 150 s, then SIGTERM; the log of train.py gives the
# rate, nvidia-smi the peak memory. Run 3b on this GPU (speed_synth3b.sh, 08:26 UTC, during the copy): 10.15 steps/s, 6,800 MiB.
#   (on the box) G=0 bash speed_synth3c.sh > /workspace/logs/speed_synth3c.log 2>&1
set -uo pipefail
G=${G:-0}; O=/workspace/smoke3c; mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--arch timestral --query-tokens --rep-weight 0 --window 32768 --batch-size 64 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --log-every 100 --save-dir $O"
FLAGS3="--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1"
for arm in "run3c:/workspace/code_c9239c99:--sigreg-h-sphere true" "run3b:/workspace/code_33e5df3d:"; do
  name=${arm%%:*}; rest=${arm#*:}; C=${rest%%:*}; extra=${rest#*:}
  echo "$(date -u +%FT%TZ) start $name on GPU $G: code $C, $FLAGS3 $extra"
  ( cd "$C" && timeout -s TERM 150 python3 train.py $COMMON $FLAGS3 $extra --run-name "speed_$name" ) > "$O/speed_$name.log" 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2> /dev/null; do
    m=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1); [ "$m" -gt "$peak" ] && peak=$m; sleep 2
  done
  echo "$(date -u +%FT%TZ) end $name: peak GPU memory $peak MiB"; grep -E '^\[ *[0-9]+\] loss=' "$O/speed_$name.log" | tail -n 4
  grep -i -m 3 -E 'error|traceback|nan' "$O/speed_$name.log" | cut -c1-200
done
