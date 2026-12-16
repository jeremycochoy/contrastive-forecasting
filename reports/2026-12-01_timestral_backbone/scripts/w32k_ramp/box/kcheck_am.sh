#!/bin/bash
# cf#513, 2026-12-16, cf-513am GPU 3: check (a) of the orchestrator: the fused kernels of 8 heads of 24 (code 3931095a)
# against the masked float32 torch attention at 256 and 1,024 patch tokens (patch 32 at windows 8,192 and 32,768).
# head24_window_check.py has PATCH 16, so --window 4096 gives 256 tokens (block 32) and --window 16384 gives 1,024 tokens
# (block 128): the token shapes and the forecast blocks of patch 32 at the windows 8,192 and 32,768.
cd /workspace/kcheck || exit 2
for w in 4096 16384; do
  echo "$(date -u +%FT%TZ) window $w (patch tokens $((w / 16)))"
  CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID python3 head24_window_check.py --code /workspace/cf513/code_3931095a --out head24_p32.jsonl --window $w --batch 16 --memory-mib 4096
  echo "$(date -u +%FT%TZ) window $w: exit code $?"
done
