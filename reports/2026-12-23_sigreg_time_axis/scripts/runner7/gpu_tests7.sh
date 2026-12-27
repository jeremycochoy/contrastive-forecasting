#!/bin/bash
# cf#528 λ=1/10 (run_brief_lambda10.md, "The GPU tests of the code before the start"): gpu_tests6.sh of runner6, unchanged but this
# header. tests/test_kernels.py and tests/test_sigreg_residual.py of the run tree /workspace/code_33e5df3d_cdn (33e5df3d with the
# CDN patch of data.py) on GPU 0, with a compile cache of its own. The text of runner6:
# cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): gpu_tests5.sh of runner5, unchanged. The GPU tests of 33e5df3d before
# the trainer: tests/test_kernels.py and tests/test_sigreg_residual.py, on GPU 0 and on GPU 1, each with a compile cache of its own.
# The text of runner5:
# cf#528 L_align 1 (run_brief_lalign1.md): gpu_tests4.sh of runner4, unchanged. The GPU tests of each code tree before the trainers:
# 33e5df3d tests/test_kernels.py and tests/test_sigreg_residual.py, 0ba21599 (= 6ca9d28a) the same and tests/test_sigreg_f.py.
# The text of runner4: for 33e5df3d
# tests/test_kernels.py and tests/test_sigreg_residual.py, for 4f5f4dc7 tests/test_kernels.py). gpu_tests_box3c.sh of run 3c with
# the test files as arguments. pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the packages of the box
# (--system-site-packages): the Python of the runs gets no new package.
#   (on the box) C=/workspace/code_<sha8> CUDA_VISIBLE_DEVICES=<GPU> bash gpu_tests7.sh <test file> [...] > /workspace/logs/gpu_tests_<sha8>_gpu<GPU>.log 2>&1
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
