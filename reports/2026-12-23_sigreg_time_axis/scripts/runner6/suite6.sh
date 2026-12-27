#!/bin/bash
# cf#528 c144, the task of the cf#528 orchestrator (2026-12-26 23:4x UTC): the full test suite of commit 108cd141 (the merge of
# origin/experiments, #527, into the #528 branch) on one GPU of cf-528i, next to a head, with a compile cache of its own:
#   python3 -m pytest -q -p no:cacheprovider tests/
# With the pytest 9.0.1 of /workspace/test_venv (gpu_tests6.sh makes it: --system-site-packages, thus the packages of the box),
# -rfEs (one line for each failure, error and skip) and --continue-on-collection-errors (a file that stops on a module that the
# box does not have: the other files run). 4 CPU threads, as a score (the jobs of the run keep their CPU). A sampler writes
# the used memory of the GPU each 2 s (the head of the run holds about 25.2 GB of 32.6 GB); the last line gives its peak.
#   (on the box) C=/workspace/code_108cd141 CUDA_VISIBLE_DEVICES=<GPU> CUDA_DEVICE_ORDER=PCI_BUS_ID \
#     TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/suite_108cd141 bash suite6.sh [pytest arguments, default tests/] \
#     > /workspace/logs/suite_108cd141_gpu<GPU>.log 2>&1
set -uo pipefail
V=/workspace/test_venv; C=${C:?}; G=${CUDA_VISIBLE_DEVICES:?}
log() { echo "$(date -u +%FT%TZ) suite: $*"; }
[ -x "$V/bin/pytest" ] || { log "ABORT: no $V/bin/pytest"; exit 2; }
[ -n "${TORCHINDUCTOR_CACHE_DIR:-}" ] || { log "ABORT: no TORCHINDUCTOR_CACHE_DIR"; exit 2; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); code $C; GPU $G: $(nvidia-smi -i "$G" --query-gpu=name,memory.used --format=csv,noheader); TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR; $OMP_NUM_THREADS threads"
cd "$C" || exit 2
M=$(mktemp); ( while sleep 2; do nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$M" 2> /dev/null &
mem=$!
args=("$@"); [ ${#args[@]} -gt 0 ] || args=(tests/)
log "start: python -m pytest -q -p no:cacheprovider -rfEs --continue-on-collection-errors ${args[*]}"
"$V/bin/python" -m pytest -q -p no:cacheprovider -rfEs --continue-on-collection-errors "${args[@]}"
rc=$?
kill "$mem" 2> /dev/null
log "end: rc $rc; the used memory of GPU $G during the suite: $(sort -n "$M" | head -n 1) to $(sort -n "$M" | tail -n 1) MiB ($(grep -c . "$M") samples)"
rm -f "$M"
exit "$rc"
