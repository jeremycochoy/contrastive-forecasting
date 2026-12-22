"""cf#513, 2026-12-22 (cf-513av): the bf16 matmul speed of one GPU (8192 x 8192, 200 products after 20 of warm-up), to compare
the GPUs of the box (GPU 1 showed 100 % use, 111 W and no process of the container before any job).
    CUDA_VISIBLE_DEVICES=<GPU> python3 gpu_speed.py
"""
import time
import torch
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(20):
    a @ b
torch.cuda.synchronize()
t = time.time()
for _ in range(200):
    a @ b
torch.cuda.synchronize()
dt = time.time() - t
print(f"{torch.cuda.get_device_name(0)}: 200 bf16 matmuls 8192^3 in {dt:.3f} s: {200 * 2 * 8192 ** 3 / dt / 1e12:.1f} TFLOPS")
