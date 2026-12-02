"""The peak GPU memory and the speed of the training step of the Timestral backbone with the query tokens, on rows of
--window values (#513, implement briefs of rounds 5 and 6).

The step is that of train.py (sign flip, mixup, latent_objective, backward, AdamW, EMA update) on random walks with
no left padding: each patch is real, thus the loss terms have their largest size. Each batch size runs 1 step of
warmup, then --steps steps. The peak is torch.cuda.max_memory_reserved over these steps: the memory of the allocator
of the process, without the CUDA context. A line through the peaks of the batch sizes gives the peak of a larger batch.
With --kernel fused, scaled_dot_product_attention can run only a fused kernel: a step with the math kernel stops.

    python3 window_memory.py --window 4096 --batch-sizes 4,8,12 --loss align --out peaks.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import train  # noqa: E402

FUSED = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]
KERNELS = {"any": [SDPBackend.MATH] + FUSED, "fused": FUSED}


def one_step(model, opt, x, ids, args):
    opt.zero_grad()
    x, freq_embs, seas_embs, _ = train.mixup(train.sign_flip(x), ids, ids, model, args.mixup_p)
    loss, _, _ = train.latent_objective(model, x, ids, ids, freq_embs, seas_embs, args)
    loss.backward()
    opt.step()
    model.update_teacher(train.ema_tau_at(1, args))
    return loss.item()


def measure(window, batch, loss, steps, device):
    """{peak MiB, steps per second, loss} of `steps` steps at `batch` rows of `window` values."""
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--window", str(window), "--batch-size",
                             str(batch), "--loss", loss, "--device", device])
    torch.manual_seed(0)
    model, opt = train.build(args, torch.device(device))
    model.train()
    x = (10.0 + torch.cumsum(torch.randn(batch, window, 1), dim=1)).to(device)
    ids = torch.zeros(batch, dtype=torch.long, device=device)
    one_step(model, opt, x, ids, args)   # the first step: the CUDA kernels and their workspaces
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = [one_step(model, opt, x, ids, args) for _ in range(steps)]
    torch.cuda.synchronize()
    out = dict(window=window, batch=batch, loss=loss, forecast_block=args.forecast_block,
               peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
               peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
               steps_per_s=steps / (time.perf_counter() - start), finite=bool(np.isfinite(losses).all()))
    del model, opt, x
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--batch-sizes", default="4,8,12")
    p.add_argument("--loss", choices=("align", "contrastive"), default="align")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--kernel", choices=KERNELS, default="any", help="the kernels of scaled_dot_product_attention")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = []
    for batch in map(int, args.batch_sizes.split(",")):
        with sdpa_kernel(KERNELS[args.kernel]):
            rows.append(dict(measure(args.window, batch, args.loss, args.steps, args.device), kernel=args.kernel))
        print(json.dumps(rows[-1]), flush=True)
    sizes = np.array([r["batch"] for r in rows], dtype=float)
    fit = {}
    for key in ("peak_reserved_mib", "peak_allocated_mib"):
        slope, base = np.polyfit(sizes, [r[key] for r in rows], 1)
        fit[key] = dict(base_mib=base, mib_per_row=slope, at_128=base + 128 * slope, at_256=base + 256 * slope)
    print(json.dumps(fit), flush=True)
    Path(args.out).write_text(json.dumps(dict(rows=rows, fit=fit), indent=1) + "\n")


if __name__ == "__main__":
    main()
