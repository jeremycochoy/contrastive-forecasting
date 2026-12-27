#!/bin/bash
# cf#528 λ=1/10: the look-ahead rates on new chunks (rate7.py, seeds that no other test used), on the CPU, with no token:
#   7. the trainer stream, look-ahead 4 chunks, 32 threads, seed 2, 300 batches (the 4 threads of the trainer).
#   8. the head stream, look-ahead 4 chunks, 32 threads, seed 20260801, 100 batches (the 3 threads of a head).
#   9. the head stream, look-ahead 8 chunks, 64 threads, seed 20260802, 100 batches.
#   (on the box) cd /workspace/runner7 && setsid -f nohup bash measure7d.sh > logs/measure7d.log 2>&1 < /dev/null
cd /workspace/runner7 || exit 2
C=/workspace/code_33e5df3d_cdn
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES=
log() { echo "$(date -u +%FT%TZ) measure7d: $*"; }
log "7. start"; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 rate7.py $C trainer 2 300 4 32; log "7. end: rc $?"
log "8. start"; OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 timeout 900 python3 rate7.py $C head 20260801 100 4 32; log "8. end: rc $?"
log "9. start"; OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 timeout 900 python3 rate7.py $C head 20260802 100 8 64; log "9. end: rc $?"
log "end"
