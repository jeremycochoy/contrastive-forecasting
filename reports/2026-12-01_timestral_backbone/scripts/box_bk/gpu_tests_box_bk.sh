#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, check 2): gpu_tests_box.sh of runner/box_av with the 5 test files of 756450d0 that
# have GPU parts or the muP rules: test_kernels.py, test_timestral_blocks.py, test_mup.py (the earlier boxes), test_speed.py and
# test_gpu_generator.py, on one GPU of cf-513bk. pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the packages of
# the box (--system-site-packages): the Python of the run gets no new package.
#   (on the box) C=/workspace/cf513/code_<sha8> CUDA_VISIBLE_DEVICES=<GPU> bash gpu_tests_box_bk.sh > /workspace/logs/gpu_tests_<sha8>.log 2>&1
set -uo pipefail
V=/workspace/test_venv; C=${C:?}
log() { echo "$(date -u +%FT%TZ) gpu_tests: $*"; }
[ -x "$V/bin/pytest" ] || { python3 -m venv --system-site-packages "$V" && PIP_UPLOADED_PRIOR_TO=P7D "$V/bin/pip" install -q pytest==9.0.1 || { log "ABORT: no pytest"; exit 2; }; }
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); code $C; GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.used --format=csv,noheader)"
cd "$C" || exit 2
for f in tests/test_kernels.py tests/test_timestral_blocks.py tests/test_mup.py tests/test_speed.py tests/test_gpu_generator.py; do
  log "start $f"
  "$V/bin/python" -m pytest -p no:cacheprovider -q -rs "$f" 2>&1 | tail -n 25
  log "end $f: rc ${PIPESTATUS[0]}"
done
log "end"
