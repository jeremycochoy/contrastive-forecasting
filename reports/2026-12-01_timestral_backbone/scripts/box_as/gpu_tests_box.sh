#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): gpu_tests_box_e2c14843.sh of box_ar with the code folder from the environment (C):
# the 3 GPU test files of the code of the sphere commit on one GPU of cf-513as. pytest 9.0.1 (the version of elisa) goes to a
# separate venv that sees the packages of the box (--system-site-packages): the Python of the run gets no new package.
#   (on the box) C=/workspace/cf513/code_<sha8> CUDA_VISIBLE_DEVICES=<GPU> bash gpu_tests_box.sh > /workspace/logs/gpu_tests_<sha8>.log 2>&1
set -uo pipefail
V=/workspace/test_venv; C=${C:?}
log() { echo "$(date -u +%FT%TZ) gpu_tests: $*"; }
[ -x "$V/bin/pytest" ] || { python3 -m venv --system-site-packages "$V" && PIP_UPLOADED_PRIOR_TO=P7D "$V/bin/pip" install -q pytest==9.0.1 || { log "ABORT: no pytest"; exit 2; }; }
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); code $C; GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.used --format=csv,noheader)"
cd "$C" || exit 2
for f in tests/test_kernels.py tests/test_speed.py tests/test_timestral_blocks.py; do
  log "start $f"
  "$V/bin/python" -m pytest -p no:cacheprovider -q -rs "$f" 2>&1 | tail -n 25
  log "end $f: rc ${PIPESTATUS[0]}"
done
log "end"
