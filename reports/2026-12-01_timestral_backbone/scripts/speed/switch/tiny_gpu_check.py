"""A tiny check of Triton and torch.compile on the GPU of a box (cf#513, run brief round 5: the boxes had no
gcc). One Triton kernel (an add of 2 vectors) and one compiled function (sin(a) * a + 1), each against torch.
It needs about 300 MiB of GPU memory. Exit code 1 at a mismatch.
    python3 tiny_gpu_check.py
"""
import shutil
import sys
import time

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


def main():
    print(f"torch {torch.__version__}, triton {triton.__version__}, {torch.cuda.get_device_name()}, "
          f"gcc {shutil.which('gcc')}, cc {shutil.which('cc')}")
    x = torch.randn(10000, device="cuda")
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    t = time.time()
    add_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, out, x.numel(), BLOCK=1024)
    torch.cuda.synchronize()
    ok_triton = torch.equal(out, x + y)
    print(f"Triton kernel: {'PASS' if ok_triton else 'FAIL'} ({time.time() - t:.1f} s with the build)")
    f = torch.compile(lambda a: torch.sin(a) * a + 1)
    t = time.time()
    z = f(x)
    torch.cuda.synchronize()
    ok_compile = torch.allclose(z, torch.sin(x) * x + 1, atol=1e-6)
    print(f"torch.compile: {'PASS' if ok_compile else 'FAIL'} ({time.time() - t:.1f} s with the compile), "
          f"peak reserved {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB")
    sys.exit(0 if ok_triton and ok_compile else 1)


if __name__ == "__main__":
    main()
