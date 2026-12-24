"""The share of the latents of a head step that the loss reads (cf#513, the head speed round): the query tokens of the
target rows in a forecast block, with a real value in their patch. The head of train_head.py decodes all the latents
of a step, [256, 512]. The blocks come from the CPU generator at --seed, as in a head run.
    python3 kept_share.py <code folder> <backbone> <batch folder> --batches 8
"""
import argparse
import glob
import os
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("backbone")
p.add_argument("batches")
p.add_argument("--batches-count", type=int, default=8)
a = p.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train_head  # noqa: E402

torch.manual_seed(20260722)
backbone = M.load_backbone(a.backbone, "cpu", "fp16")
batches = torch.load(sorted(glob.glob(os.path.join(a.batches, "batches_*.pt")))[0], weights_only=False)
shares = []
for batch in batches[:a.batches_count]:
    x = batch[0]
    series = M.Series(*batch[3:], "cpu")
    x_norm, keep = train_head.normalise(backbone, x)
    pad = M.patch_padding(backbone.rev_norm.pad_mask, train_head.P)
    start = M.first_patches(pad[:, :, 0], series) + 1
    anchor, active = series.blocks(start, pad.shape[1], backbone.block_size)
    active = TB.reading_queries(anchor, active, TB.key_validity(pad[:, :, 0]))
    _, kept = train_head.query_targets(backbone.rev_norm, x, x_norm, keep, anchor, active)
    kept = kept & ~series.covariate()[:, None, None]
    token = kept.any(-1)
    shares.append((token.float().mean().item(), active.float().mean().item(), kept.float().mean().item()))
    print(f"tokens read by the loss {shares[-1][0]:.3f}, active query tokens {shares[-1][1]:.3f}, "
          f"values read by the loss {shares[-1][2]:.3f}", flush=True)
print("mean share of the tokens read by the loss:", sum(s[0] for s in shares) / len(shares))
