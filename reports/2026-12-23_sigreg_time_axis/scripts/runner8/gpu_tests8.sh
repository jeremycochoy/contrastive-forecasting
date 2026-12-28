#!/bin/bash
# cf#528 λ=1/100 (run_brief_lambda100.md, "The GPU tests of the code before the start": tests/test_kernels.py,
# tests/test_sigreg_residual.py and tests/test_lambda.py): gpu_tests7.sh of runner7, unchanged but this header. The test files of
# the run tree /workspace/code_c2d3a0da on GPU 0, with a compile cache of its own (TORCHINDUCTOR_CACHE_DIR of the command line).
# pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the packages of the box (--system-site-packages): the
# Python of the runs gets no new package.
#   (on the box) C=/workspace/code_c2d3a0da CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_CACHE_DIR=/workspace/inductor_cache/gpu_tests
#     bash gpu_tests8.sh <test file> [...] > /workspace/logs/gpu_tests_c2d3a0da_gpu0.log 2>&1
set -uo pipefail
V=/workspace/test_venv; C=${C:?}
log() { echo "$(date -u +%FT%TZ) gpu_tests: $*"; }
# cf-528f, 19:07 UTC: 4 tests at once made the venv at the same time, and one found no pip ("ABORT: no pytest"). A lock now.
exec 9> /workspace/test_venv.lock; flock 9
[ -x "$V/bin/pytest" ] || { python3 -m venv --system-site-packages "$V" && PIP_UPLOADED_PRIOR_TO=P7D "$V/bin/pip" install -q pytest==9.0.1 || { log "ABORT: no pytest"; exit 2; }; }
flock -u 9
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); code $C; GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.used --format=csv,noheader)"
cd "$C" || exit 2
for f in "$@"; do
  log "start $f"
  "$V/bin/python" -m pytest -p no:cacheprovider -q -rs "$f" 2>&1 | tail -n 25
  log "end $f: rc ${PIPESTATUS[0]}"
done
log "end"
