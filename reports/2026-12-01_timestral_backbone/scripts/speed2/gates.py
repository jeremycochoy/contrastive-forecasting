"""Gates 1 and 2 of the second speed round (#513): the gradient of a step on 8 batches, with fixed random draws.

- Gate 1, the equations: the code after a change against the code before it, both with float32 layers and float32 (IEEE)
  products in the kernels, |after - before| / |before| over all the gradients.
- Gate 2, the precision: |code - fp32| / |fp32| of the code as it trains (bf16 layers), against the first code folder in
  float32. The limit is 1.1 times the value of the first code folder.

A process runs one code folder in one precision. It starts from the save of the setup and keeps the weights. The batches
have 96 rows: a float32 step of 256 rows does not fit in 32 GB. The setup `real` takes 2 batches from each batch of
batches_real.pt: 76 real rows, 10 composite rows and 10 crossfade rows.

    python3 gates.py --work /workspace/speed --codes base,c1,c2,c3,c4,c5 --setups align,real,contrastive --out gates.json
"""
import argparse
import functools
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

import setups

SEED, ROWS = 20260520, 96


def half_batches(path):
    """8 batches of 96 rows from the 4 batches of 256 rows (204 real, 26 composite, 26 crossfade)."""
    out = []
    for batch in torch.load(path):
        for k in (0, 1):
            rows = torch.cat([torch.arange(76) + 102 * k, 204 + 13 * k + torch.arange(10), 230 + 13 * k + torch.arange(10)])
            out.append(tuple(t[rows] for t in batch))
    return out


def float32_products(kernels):
    """The float32 products of torch in the kernel of the series negatives, in the code before and after its change."""
    if hasattr(kernels, "SERIES_DTYPE"):
        kernels.SERIES_DTYPE = torch.float32
    else:
        kernels.series_lse_forward = functools.partial(kernels.series_lse_forward, precision="ieee")


def one(args, code, precision, setup):
    c, spec, work = setups.load_code(args.work / "code" / code), setups.SETUPS[setup], args.work
    run = c.train.parse_args(spec["flags"].split() + ["--batch-size", str(ROWS)])
    if precision == "fp32":
        run.precision = "fp32"
        float32_products(c.kernels)
    if "batches" in spec:
        batches = half_batches(work / spec["batches"])
    else:
        stream = c.data.batches(ROWS, run.mix, run.arma_ratio, run.composite_ratio, run.crossfade_ratio, run.triplets,
                                seed=SEED, window=run.window)
        batches = [next(stream) for _ in range(args.batches)]
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    model, opt = c.train.build(run, device)
    model.load_state_dict(torch.load(work / spec["save"], map_location=device))
    model.train()
    out = []
    for i, batch in enumerate(batches[:args.batches]):
        x, freq, seas = (c.model.to_device(t, device) for t in batch[:3])
        series = c.model.Series(*batch[3:], device) if run.covariates else None
        opt.zero_grad()
        torch.manual_seed(SEED + i)
        torch.cuda.manual_seed_all(SEED + i)
        loss, terms, _ = c.train.latent_objective(model, c.train.sign_flip(x), freq, seas, None, None, run, series)
        loss.backward()
        grads = torch.cat([p.grad.detach().float().flatten() for _, p in sorted(model.named_parameters())
                           if p.grad is not None])
        out.append(dict(loss=loss.item(), terms={k: float(v) for k, v in terms.items()}, grads=grads.cpu()))
    return out


def rel(a, b):
    """|a - b| / |b| of the gradients of each batch."""
    out = []
    for x, y in zip(a, b):
        x, y = x["grads"].cuda().double(), y["grads"].cuda().double()
        out.append(float((x - y).norm() / y.norm()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/workspace/speed"))
    p.add_argument("--codes", required=True, help="the code folders, in the order of the changes")
    p.add_argument("--setups", default="align,real,contrastive")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--again", action="store_true", help="run each process again, also with its file of gradients")
    p.add_argument("--one", help="<code>:<precision>:<setup>, the work of one process")
    args = p.parse_args()
    grads = args.work / "grads"
    grads.mkdir(exist_ok=True)
    if args.one:
        torch.save(one(args, *args.one.split(":")), grads / f"{args.one.replace(':', '_')}.pt")
        return
    codes, result = args.codes.split(","), {}
    for setup in args.setups.split(","):
        runs = {}
        for code in codes:
            for precision in ("fp32", "bf16"):
                name = f"{code}:{precision}:{setup}"
                path = grads / f"{name.replace(':', '_')}.pt"
                if args.again or not path.exists():
                    done = subprocess.run([sys.executable, __file__, "--one", name] + sys.argv[1:], capture_output=True,
                                          text=True)
                    if done.returncode:
                        raise SystemExit(f"{name} FAILED\n" + "\n".join((done.stdout + done.stderr).splitlines()[-12:]))
                runs[code, precision] = torch.load(path)
        exact, rows = runs[codes[0], "fp32"], []
        limit = 1.1 * statistics.mean(rel(runs[codes[0], "bf16"], exact))
        pairs = list(zip(codes[:-1], codes[1:])) + ([(codes[0], codes[-1])] if len(codes) > 2 else [])
        print(f"\n{setup}: {args.batches} batches of {ROWS} rows. Gate 2, the limit: {limit:.3e}")
        print(f"{'change':<14}{'gate 1: mean':>14}{'largest':>11}{'gate 2: mean':>15}{'/ first code':>14}  each batch of gate 2")
        for before, after in [(None, codes[0])] + pairs:
            g1 = rel(runs[after, "fp32"], runs[before, "fp32"]) if before else [0.0]
            g2 = rel(runs[after, "bf16"], exact)
            rows.append(dict(before=before, after=after, gate1=g1, gate2=g2, gate2_limit=limit,
                             loss=[r["loss"] for r in runs[after, "bf16"]]))
            print(f"{(before + ' -> ' if before else '') + after:<14}{statistics.mean(g1):>14.2e}{max(g1):>11.2e}"
                  f"{statistics.mean(g2):>15.3e}{1.1 * statistics.mean(g2) / limit:>14.3f}  "
                  + " ".join(f"{v:.2e}" for v in g2), flush=True)
        result[setup] = rows
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
