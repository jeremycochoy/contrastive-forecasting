"""One step batch of the run configuration (#513, implement brief round 7): the first batch of the Timestral mix at
--window 4096 from the Hub stream (HF_TOKEN in the environment), with the seed of train.py. The speed and parity
scripts read it: (x [B, 4096, 1] float32, frequency ids [B], seasonality ids [B]), on the CPU.

    python3 make_batch.py --code <code folder> --out batch_256x4096.pt
"""
import argparse
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20260520)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import data
    batches = data.batches(args.batch_size, "timestral", 0.0, 0.1, 0.1, 0, seed=args.seed, window=args.window)
    x, freq, seas = next(batches)
    torch.save((x, freq, seas), args.out)
    pad = (x == 0).cumprod(dim=1).sum(dim=1).squeeze(-1)
    print(f"{tuple(x.shape)} rows, left padding: {int((pad > 0).sum())} rows, mean {float(pad.float().mean()):.0f} values")


if __name__ == "__main__":
    main()
