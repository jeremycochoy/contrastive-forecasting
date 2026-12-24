#!/bin/bash
# cf#513, 2026-12-20: the GPU tests of code_e2c14843 on elisa GPU 0 (RTX 4090, the system python3: torch 2.8.0, Triton 3.4.0),
# before the start of the trainer: tests/test_kernels.py, tests/test_speed.py, tests/test_timestral_blocks.py (the 3 GPU test
# files of the earlier runs). The counts go to logs/gpu_tests.log.
#   setsid -f nohup bash gpu_tests.sh > logs/gpu_tests.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513
cd "$CF/code_e2c14843" || exit 2
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "$(date -u +%FT%TZ) gpu_tests: $(python3 -c 'import torch, triton; print("torch", torch.__version__, "Triton", triton.__version__, torch.cuda.get_device_name(0))')"
for t in tests/test_kernels.py tests/test_speed.py tests/test_timestral_blocks.py; do
  python3 -m pytest -q -p no:cacheprovider "$t" 2>&1 | tail -n 3 | sed "s#^#$t: #"
done
echo "$(date -u +%FT%TZ) gpu_tests: end"
