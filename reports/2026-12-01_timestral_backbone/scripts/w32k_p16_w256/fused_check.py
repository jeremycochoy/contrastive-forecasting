"""cf#513, 2026-12-17 (run_w32k_w256_brief.md, run B): the check of the heads and of the fused kernels of a run. train.py
prints no line on them, so this check builds the model as the trainer does (train.parse_args and train.build of the code
of the run, on the GPU of the run): the head size is width / heads, and train.build sets model.fused from
kernels.attention_available. A head size of kernels.HEADS_SIZES runs the kernels of all heads.
    python3 fused_check.py <code folder> -- <the FLAGS of the run>
"""
import sys

import torch

cut = sys.argv.index("--")
sys.path.insert(0, sys.argv[1])
import kernels  # noqa: E402
import train  # noqa: E402

args = train.parse_args(sys.argv[cut + 1:] + ["--compile", "false"])
device = torch.device("cuda")
model, opt = train.build(args, device)
head = args.width // args.heads
print(f"{args.run_name}: width {args.width}, {args.heads} heads of {head}; {sum(p.numel() for n, p in model.named_parameters() if not n.startswith('teacher_')):,} parameters")
print(f"model.fused {getattr(model, 'fused', None)} (kernels.attention_available(cuda, {head}) = {kernels.attention_available(device, head)}); "
      f"the kernels of all heads (HEADS_SIZES {kernels.HEADS_SIZES}): {'yes' if head in kernels.HEADS_SIZES else 'no'}")
ok = getattr(model, "fused", False) and head in kernels.HEADS_SIZES and args.heads == 8 and head == 32
print("PASS: 8 heads of 32 and the fused kernels of all heads" if ok else "FAIL")
sys.exit(0 if ok else 1)
