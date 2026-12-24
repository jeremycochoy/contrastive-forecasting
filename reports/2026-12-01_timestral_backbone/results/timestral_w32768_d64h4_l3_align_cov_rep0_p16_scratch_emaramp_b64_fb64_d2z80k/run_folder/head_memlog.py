"""cf#513, 2026-12-21 (runner 2, the order of the orchestrator): the GPU memory of a head on elisa GPU 0 (24,564 MiB).
No head of a window-32,768 run ran on a 24 GB GPU before: the heads of run C and R32 had an nvidia-smi peak of 29,976 and
28,308 MiB on a 5090. head_lookahead.py (its __main__ block only) calls this module around train_head.main(). The math and
the flags of the head do not change: the module only reads the statistics of the PyTorch allocator.
  - start(): a thread writes, each EVERY s, a line to logs/head_<k>k_mem.tsv of the run folder: unix time,
    memory_allocated, max_memory_allocated, memory_reserved, max_memory_reserved (MiB). It writes nothing before CUDA starts.
  - report(): one line in the head log: max_memory_allocated and max_memory_reserved, at the end or at an error (for
    example torch.OutOfMemoryError: head_lookahead.py then raises the error again).
"""
import os
import re
import threading
import time

import torch

EVERY = float(os.environ.get("HEAD_MEMLOG_EVERY", "10"))


def stats():
    """(allocated, max allocated, reserved, max reserved) in bytes, or None before CUDA starts."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return (torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated(),
            torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved())


def path_of(argv, folder):
    """logs/head_<k>k_mem.tsv of the run folder, with k from --backbone <...>_<k>k.pth."""
    k = "x"
    for i, a in enumerate(argv[:-1]):
        if a == "--backbone":
            m = re.search(r"_(\d+)k\.pth$", argv[i + 1])
            k = m.group(1) if m else k
    return os.path.join(folder, "logs", f"head_{k}k_mem.tsv")


def start(path, every=EVERY):
    def loop():
        while True:
            s = stats()
            if s is not None:
                with open(path, "a") as f:
                    f.write(f"{int(time.time())}\t" + "\t".join(f"{v / 2 ** 20:.0f}" for v in s) + "\n")
            time.sleep(every)
    threading.Thread(target=loop, daemon=True).start()


def report(where):
    s = stats()
    if s is None:
        print(f"head_memlog ({where}): CUDA did not start", flush=True)
        return
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    print(f"head_memlog ({where}): max_memory_allocated {s[1] / 2 ** 20:,.0f} MiB, max_memory_reserved "
          f"{s[3] / 2 ** 20:,.0f} MiB, of {total / 2 ** 20:,.0f} MiB", flush=True)
