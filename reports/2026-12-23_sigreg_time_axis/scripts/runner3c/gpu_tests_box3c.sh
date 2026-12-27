#!/bin/bash
# cf#528 run 3c (run_brief_r3c.md, "Before the trainer starts"): the GPU tests of the go commit c9239c99 on one GPU of cf-528d, as for runs 1 to 3b.
# The text of gpu_tests_box3b.sh of run 3b (gpu_tests_box3.sh of run 3), with the 4 test files of the brief: test_kernels.py, test_sigreg_batch.py,
# test_sigreg_time.py and test_sigreg_residual.py. pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the
# packages of the box (--system-site-packages): the Python of the run gets no new package.
#   (on the box) C=/workspace/code_c9239c99 CUDA_VISIBLE_DEVICES=<GPU> bash gpu_tests_box3c.sh > /workspace/logs/gpu_tests_c9239c99_gpu<GPU>.log 2>&1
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
