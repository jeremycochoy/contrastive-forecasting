"""The time of the B4 passes of score.py of a code folder (cf#513, the head speed round): Forecaster.b4 of a batch of
windows of random walks with left padding, for 3 horizons (48, 480 and 720 values, the hourly short, medium and long
terms) with the full context and with --context 1024. The batch size is that of score.py. The time is the median of
--repeats calls after one call, with a sync of the GPU at the end of each call. One JSON line goes to --out.
    python3 b4_time.py <code folder> <backbone> <head> --out b4.jsonl --label old
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch


def contexts(n, window, seed=0):
    """[n, window, 1]: random walks around 10, with 0 to 3/4 of the window of left padding."""
    g = torch.Generator().manual_seed(seed)
    x = 10.0 + torch.cumsum(torch.randn(n, window, 1, generator=g), dim=1)
    pads = torch.randint(0, 3 * window // 4, (n,), generator=g)
    for row, pad in enumerate(pads):
        x[row, :pad] = 0.0
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("code")
    p.add_argument("backbone")
    p.add_argument("head")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    sys.path.insert(0, os.path.abspath(args.code))
    import model as M
    import score
    from train_head import load_head
    device = torch.device("cuda")
    backbone = M.load_backbone(args.backbone, device, "fp32")
    if hasattr(M, "fuse_frozen"):   # score.main of the new code does this
        M.fuse_frozen(backbone, device)
    head = load_head(args.head, backbone.width).to(device)
    result = dict(label=args.label, code=os.path.abspath(args.code), gpu=torch.cuda.get_device_name(),
                  fused=bool(getattr(backbone, "fused", False)), ms={})
    for context in (None, 1024):
        for horizon in (48, 480, 720):
            forecaster = score.Forecaster(backbone, head, horizon, "H", device, context)
            x = contexts(forecaster.batch, forecaster.context).to(device)
            times = []
            for _ in range(args.repeats + 1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                forecaster.b4(x)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            key = f"context {forecaster.context}, horizon {horizon}, {forecaster.batch} windows"
            result["ms"][key] = 1e3 * statistics.median(times[1:])
            print(f"{key}: {result['ms'][key]:.1f} ms", flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
