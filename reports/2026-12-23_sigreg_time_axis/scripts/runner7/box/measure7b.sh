#!/bin/bash
# cf#528 λ=1/10: the 4th stream measurement on the box, after measure7.sh (the trainer stream of test 1 gave about 3.6 batches/s, below
# the 5 of the brief): stream_hash.py with the look-ahead of train_lookahead.py (4 chunks, 32 threads), on the CPU, with no token
# and the 4 threads of the trainer. The 30 hashes must equal hash_old.txt.
#   (on the box) cd /workspace/runner7 && setsid -f nohup bash measure7b.sh > logs/measure7b.log 2>&1 < /dev/null
cd /workspace/runner7 || exit 2
C=/workspace/code_33e5df3d_cdn
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES=
log() { echo "$(date -u +%FT%TZ) measure7b: $*"; }
until grep -q 'measure7: end' logs/measure7.log 2> /dev/null; do sleep 5; done
log "4. start: la_stream_hash.py 4 32 stream_hash.py $C 300 30 (head_lookahead.py md5 $(md5sum head_lookahead.py | cut -c1-8))"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 la_stream_hash.py 4 32 stream_hash.py $C 300 30 hash_box_la4.txt; log "4. end: rc $?"
if cmp -s hash_box_la4.txt hash_old.txt; then log "4. the 30 hashes = hash_old.txt"; else log "4. HASH MISMATCH: first different line $(diff <(cat -n hash_old.txt) <(cat -n hash_box_la4.txt) | grep -m 1 '^[<>]')"; fi
log "end"
