#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md, "The stream test on the box, before the trainer": "As runner7 did: stream_hash.py with the
# python of the trainer, no token, and CUDA_VISIBLE_DEVICES=. The 30 hashes must equal hash_box.txt of cf-528j (runner7). Else stop
# and send me the first different line. At 5 batches a second or more, start. Below 5, send me the rate and wait for my answer."),
# on the CPU (CUDA_VISIBLE_DEVICES=), with the python of the trainer and no token (HF_TOKEN and HUGGING_FACE_HUB_TOKEN unset,
# HF_HUB_DISABLE_IMPLICIT_TOKEN=1), with the threads of the jobs (the trainer 4, a head 3):
#   1. stream_hash.py of the orchestrator (run6/, unchanged): the trainer stream (the default stream), 300 batches, the sha256 of the
#      first 30 (hash_box8.txt), against hash_box_cf-528j.txt. The rate: "after batch 10: <n> batches/s".
#   2. The hash check of the stream path of the run folder (plan C of runner7, as check_c of cf-528k and cf-528m), with the
#      head_lookahead.py of the run folder (md5 256a4c1c: the file 520d4254 of runner7 with its docstring in ASD-STE100, the
#      same code: 4 chunks, 32 threads, pieces of 1 MB): la_stream_hash.py (the trainer, 30 batches) against hash_box_cf-528j.txt, and head_check7.py (the head, HEAD_LOOKAHEAD=4, 30 batches, 20 hashes) against
#      head_hash_default_cf-528j.txt (the default head stream of cf-528j).
#   (on the box) cd /workspace/runner8 && setsid -f nohup bash measure8.sh > logs/measure8.log 2>&1 < /dev/null
cd /workspace/runner8 || exit 2
C=/workspace/code_c2d3a0da
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES=
log() { echo "$(date -u +%FT%TZ) measure8: $*"; }
log "python3 $(command -v python3), $(python3 -c 'import torch, pyarrow, huggingface_hub, requests; print(torch.__version__, pyarrow.__version__, huggingface_hub.__version__, requests.__version__)'); token: HF_TOKEN ${HF_TOKEN:+set}${HF_TOKEN:-unset}, HUGGING_FACE_HUB_TOKEN ${HUGGING_FACE_HUB_TOKEN:+set}${HUGGING_FACE_HUB_TOKEN:-unset}, HF_HUB_DISABLE_IMPLICIT_TOKEN=$HF_HUB_DISABLE_IMPLICIT_TOKEN; md5 stream_hash.py $(md5sum < stream_hash.py | cut -c1-8), head_lookahead.py $(md5sum < head_lookahead.py | cut -c1-8)"
log "1. start: stream_hash.py $C 300 30"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 stream_hash.py $C 300 30 hash_box8.txt; log "1. end: rc $?"
if cmp -s hash_box8.txt hash_box_cf-528j.txt; then log "1. the 30 hashes = hash_box.txt of cf-528j"; else log "1. HASH MISMATCH: first different line $(diff <(cat -n hash_box_cf-528j.txt) <(cat -n hash_box8.txt) | grep -m 1 '^[<>]')"; fi
log "2. start: la_stream_hash.py 4 32 stream_hash.py $C 30 30 (the trainer path of the run folder)"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 la_stream_hash.py 4 32 stream_hash.py $C 30 30 hash_c_trainer.txt; log "2. trainer rc $?"
log "2. start: HEAD_LOOKAHEAD=4 head_check7.py $C 30 20 (the head path of the run folder)"
HEAD_LOOKAHEAD=4 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 timeout 900 python3 head_check7.py $C 30 20 hash_c_head.txt; log "2. head rc $?"
t=$(paste -d' ' hash_c_trainer.txt hash_box_cf-528j.txt | awk '$1 == $2' | wc -l); h=$(paste -d' ' hash_c_head.txt head_hash_default_cf-528j.txt | awk '$1 == $2' | wc -l)
log "2. trainer: $t of $(wc -l < hash_box_cf-528j.txt) = hash_box.txt of cf-528j; head: $h of $(wc -l < head_hash_default_cf-528j.txt) = head_hash_default.txt of cf-528j"
log "end"
