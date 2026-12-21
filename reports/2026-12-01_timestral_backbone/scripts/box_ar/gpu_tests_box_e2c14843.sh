#!/bin/bash
# cf#513, 2026-12-21: gpu_tests_box_e2c14843.sh of w32k_fb32, unchanged, for cf-513ar (GPU 2). The text of 2026-12-18:
# (run_w32k_p32fb_brief.md): the 3 GPU test files of code e2c14843 on the head GPU (GPU 1) of cf-513aq.
# pytest 9.0.1 (the version of elisa) goes to a separate venv that sees the packages of the box (--system-site-packages):
# the Python of the run gets no new package. The age rule of setup_base_box.sh: no version of less than 7 days.
#   (on the box) CUDA_VISIBLE_DEVICES=1 setsid -f nohup bash gpu_tests_box.sh > /workspace/logs/gpu_tests.log 2>&1 < /dev/null
set -uo pipefail
V=/workspace/test_venv; C=/workspace/cf513/code_e2c14843
log() { echo "$(date -u +%FT%TZ) gpu_tests: $*"; }
[ -x "$V/bin/pytest" ] || { python3 -m venv --system-site-packages "$V" && PIP_UPLOADED_PRIOR_TO=P7D "$V/bin/pip" install -q pytest==9.0.1 || { log "ABORT: no pytest"; exit 2; }; }
log "pytest: $("$V/bin/pytest" --version 2>&1 | head -n 1); GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): $(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.used --format=csv,noheader)"
cd "$C" || exit 2
for f in tests/test_kernels.py tests/test_speed.py tests/test_timestral_blocks.py; do
  log "start $f"
  "$V/bin/python" -m pytest -p no:cacheprovider -q -rs "$f" 2>&1 | tail -n 25
  log "end $f: rc ${PIPESTATUS[0]}"
done
log "end"
