#!/bin/bash
# cf#528 run 3 (run_brief_r3.md, "The go"): the GPU tests of the go commit 5271b73a on one GPU of cf-528b, as for runs 1 and 2.
# The text of gpu_tests_box2.sh of run 2, with the 4 test files of the brief: test_kernels.py, test_sigreg_batch.py,
# test_sigreg_time.py and test_sigreg_residual.py. pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the
# packages of the box (--system-site-packages): the Python of the run gets no new package.
#   (on the box) C=/workspace/code_5271b73a CUDA_VISIBLE_DEVICES=<GPU> bash gpu_tests_box3.sh > /workspace/logs/gpu_tests_5271b73a_gpu<GPU>.log 2>&1
set -uo pipefail
V=/workspace/test_venv; C=${C:?}
log() { echo "$(date -u +%FT%TZ) gpu_tests: $*"; }
[ -x "$V/bin/pytest" ] || { python3 -m venv --system-site-packages "$V" && PIP_UPLOADED_PRIOR_TO=P7D "$V/bin/pip" install -q pytest==9.0.1 || { log "ABORT: no pytest"; exit 2; }; }
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); code $C; GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.used --format=csv,noheader)"
cd "$C" || exit 2
for f in tests/test_kernels.py tests/test_sigreg_batch.py tests/test_sigreg_time.py tests/test_sigreg_residual.py; do
  log "start $f"
  "$V/bin/python" -m pytest -p no:cacheprovider -q -rs "$f" 2>&1 | tail -n 25
  log "end $f: rc ${PIPESTATUS[0]}"
done
log "end"
