#!/bin/bash
# cf#528 λ=1/10 (the cf#528 orchestrator, 2026-12-27 10:05 UTC): the 3 stream measurements on the box, before the trainer, one after
# the other, on the CPU (CUDA_VISIBLE_DEVICES=), with the python of the trainer and no token (HF_TOKEN and HUGGING_FACE_HUB_TOKEN
# unset, HF_HUB_DISABLE_IMPLICIT_TOKEN=1), with the threads of the jobs (the trainer 4, a head 3):
#   1. stream_hash.py of the orchestrator (run6/): the trainer stream, 300 batches, the sha256 of the first 30 (hash_box.txt).
#   2. head_stream.py: the head stream with the default stream, 100 batches, the sha256 of the first 20.
#   3. head_stream.py: the head stream with the look-ahead of head_lookahead.py (4 chunks, 32 threads), the same.
#   (on the box) cd /workspace/runner7 && setsid -f nohup bash measure7.sh > logs/measure7.log 2>&1 < /dev/null
cd /workspace/runner7 || exit 2
C=/workspace/code_33e5df3d_cdn
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES=
log() { echo "$(date -u +%FT%TZ) measure7: $*"; }
log "python3 $(command -v python3), $(python3 -c 'import torch, pyarrow, huggingface_hub; print(torch.__version__, pyarrow.__version__, huggingface_hub.__version__)')"
log "1. start: stream_hash.py $C 300 30"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 stream_hash.py $C 300 30 hash_box.txt; log "1. end: rc $?"
if cmp -s hash_box.txt hash_old.txt; then log "1. the 30 hashes = hash_old.txt"; else log "1. HASH MISMATCH: first different line $(diff <(cat -n hash_old.txt) <(cat -n hash_box.txt) | grep -m 1 '^[<>]')"; fi
log "2. start: head_stream.py $C 100 20 (default stream)"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 timeout 900 python3 head_stream.py $C 100 20 head_hash_default.txt; log "2. end: rc $?"
log "3. start: head_stream.py $C 100 20 4 32 (look-ahead 4 chunks, 32 threads)"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 timeout 900 python3 head_stream.py $C 100 20 head_hash_la4.txt 4 32; log "3. end: rc $?"
if cmp -s head_hash_default.txt head_hash_la4.txt; then log "3. the 20 head hashes of the look-ahead = those of the default stream"; else log "3. HEAD HASH MISMATCH"; fi
log "end"
