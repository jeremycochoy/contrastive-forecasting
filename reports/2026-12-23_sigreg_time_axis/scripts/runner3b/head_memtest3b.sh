#!/bin/bash
# cf#528 run 3b: does a head of the protocol fit on one RTX 4090 of cf-528c (24,564 MiB)? (Run on cf-528c only: logs/cf-528c/.) In run 3 on cf-528b (RTX PRO 6000,
# 97,887 MiB), nvidia-smi gave 24,863 to 25,183 MiB for each head job (jobs_box.log heartbeats). This test runs the head job of
# the run (follow_heads.sh: train_head.py --backbone <save> --head resblock --covariates --schedule linear --steps 15000) on the
# 10k save of run 3 (the same model code in 33e5df3d), for DUR s, then SIGTERM. The rows come from the Hub stream with no
# token (the local copy is not complete yet): the shapes of the batches do not change. nvidia-smi each 2 s gives the peak.
#   (on the box) G=1 SAVE=<10k save> bash head_memtest3b.sh > /workspace/logs/head_memtest3b.log 2>&1
set -uo pipefail
G=${G:-1}; C=/workspace/code_33e5df3d; O=/workspace/headtest; DUR=${DUR:-300}; SAVE=${SAVE:?}
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE
echo "$(date -u +%FT%TZ) head test on GPU $G: train_head.py --backbone $SAVE --head resblock --covariates --schedule linear --steps 15000 (the Hub stream, no token), $DUR s"
( cd "$C" && timeout -s TERM "$DUR" python3 train_head.py --backbone "$SAVE" --head resblock --covariates --schedule linear \
    --steps 15000 --log-every 50 --save-dir "$O" --run-name headtest ) > "$O/headtest.log" 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2> /dev/null; do
  m=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1); [ "$m" -gt "$peak" ] && peak=$m; sleep 2
done
echo "$(date -u +%FT%TZ) end: peak GPU memory $peak of $(nvidia-smi -i "$G" --query-gpu=memory.total --format=csv,noheader,nounits) MiB"
grep -E '^\[ *[0-9]+\]' "$O/headtest.log" | tail -n 4
grep -i -m 5 -E 'out of memory|error|traceback' "$O/headtest.log" | cut -c1-240
