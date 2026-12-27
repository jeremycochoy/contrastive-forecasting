#!/bin/bash
# cf#528 λ=1/10: the cause of the hash mismatch of test 1 (12 of 30 trainer batches of the box differ from hash_old.txt of elisa, at
# lines that are not in sequence: 3 7 9 11 14 16 22 24 25 26 28 29). After measure7b.sh, on the CPU, with no token, 40 batches each:
#   5. stream_hash.py with the plain tree /workspace/code_33e5df3d (no patch: each read goes to the Hub address), the default CPU
#      paths of the box. Its 30 hashes against hash_box.txt (the CDN tree on this box): equal = the patch gives the same batches here.
#   6. stream_hash.py with the CDN tree and the AVX2 paths (runner6, cf-528i: the AVX-512 paths of the EPYC CPU changed the bits of
#      the synthetic rows): ATEN_CPU_CAPABILITY=avx2, MKL_ENABLE_INSTRUCTIONS=AVX2, NPY_DISABLE_CPU_FEATURES = the AVX-512 features
#      of the numpy dispatch that the CPU has. Its 30 hashes against hash_old.txt: equal = the CPU paths cause the mismatch.
#   (on the box) cd /workspace/runner7 && setsid -f nohup bash measure7c.sh > logs/measure7c.log 2>&1 < /dev/null
cd /workspace/runner7 || exit 2
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
log() { echo "$(date -u +%FT%TZ) measure7c: $*"; }
first_diff() { diff <(head -n 30 "$1" | cat -n) <(head -n 30 "$2" | cat -n) | grep -m 1 '^[<>]'; }
same_lines() { paste "$1" "$2" | head -n 30 | awk '$1 == $2' | wc -l; }
until grep -q 'measure7b: end' logs/measure7b.log 2> /dev/null; do sleep 5; done
log "5. start: stream_hash.py /workspace/code_33e5df3d 40 30 (the plain tree, the default CPU paths)"
timeout 900 python3 stream_hash.py /workspace/code_33e5df3d 40 30 hash_box_plain.txt; log "5. end: rc $?"
log "5. hash_box_plain.txt against hash_box.txt (the CDN tree on this box): $(same_lines hash_box_plain.txt hash_box.txt) of 30 equal; against hash_old.txt: $(same_lines hash_box_plain.txt hash_old.txt) of 30 equal"
NPYOFF="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
log "6. start: stream_hash.py /workspace/code_33e5df3d_cdn 40 30, ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 NPY_DISABLE_CPU_FEATURES='$NPYOFF'"
ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 NPY_DISABLE_CPU_FEATURES="$NPYOFF" timeout 900 python3 -c "
import runpy, sys
from numpy.core._multiarray_umath import __cpu_features__ as f
import torch
print('numpy AVX-512 on:', [k for k in ('AVX512F', 'AVX512_SKX', 'AVX512_ICL') if f.get(k)], '| torch CPU capability:', torch.backends.cpu.get_cpu_capability(), flush=True)
sys.argv = ['stream_hash.py', '/workspace/code_33e5df3d_cdn', '40', '30', 'hash_box_avx2.txt']
runpy.run_path('stream_hash.py', run_name='__main__')
"; log "6. end: rc $?"
log "6. hash_box_avx2.txt against hash_old.txt: $(same_lines hash_box_avx2.txt hash_old.txt) of 30 equal (first different line: $(first_diff hash_old.txt hash_box_avx2.txt))"
log "end"
