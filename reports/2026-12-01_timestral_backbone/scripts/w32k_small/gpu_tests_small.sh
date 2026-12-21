#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): check 3 of the small runs on elisa GPU 0 (idle): the GPU tests of code
# e2c14843 (tests/test_kernels.py, tests/test_speed.py, tests/test_timestral_blocks.py, as gpu_tests.sh of w32k_c_rep1c),
# then the 5 tests of the head size 16 of S64 and S128 (4 heads of 16 at width 64, 8 heads of 16 at width 128):
# test_attention at 3 heads of 16 for the 3 streams (kernels.attention against scaled_dot_product_attention with the
# mask: the output and the gradients of q, k and v, in float32 and bfloat16), test_the_head_sizes_of_the_attention, and
# test_the_kernels_of_all_heads_take_the_head_sizes_24_and_32[16-False] (head 16: the kernels of one head).
# The argument: the code folder (default: code_e2c14843; a sphere run: the folder of the sphere commit).
#   bash gpu_tests_small.sh [<code folder>] > logs/gpu_tests_<when>.log 2>&1
CF=/home/jupyter/cf_runs/cf-513
cd "${1:-$CF/code_e2c14843}" || exit 2
echo "$(date -u +%FT%TZ) gpu_tests_small: code $(pwd) (git $(git rev-parse HEAD 2> /dev/null))"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "$(date -u +%FT%TZ) gpu_tests_small: $(python3 -c 'import torch, triton; print("torch", torch.__version__, "Triton", triton.__version__, torch.cuda.get_device_name(0))'), GPU 0 before: $(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
for t in tests/test_kernels.py tests/test_speed.py tests/test_timestral_blocks.py; do
  python3 -m pytest -q -p no:cacheprovider "$t" 2>&1 | tail -n 3 | sed "s#^#$t: #"
done
echo "== the 5 tests of the head size 16:"
python3 -m pytest -v -p no:cacheprovider tests/test_kernels.py \
  -k "test_attention and 3-30-3-16 or test_the_head_sizes_of_the_attention or 16-False" 2>&1 \
  | grep -E "PASSED|FAILED|ERROR| passed| failed" | sed 's/^/  /'
echo "$(date -u +%FT%TZ) gpu_tests_small: end"
