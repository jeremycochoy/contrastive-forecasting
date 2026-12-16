"""The kernel of the series negatives before and after its change (#513, the second speed round), on the unit latents that
the loss gives to it in one step of 256 rows from the save of the setup. The contrastive setup has 2 calls: the anchors h,
then the forecasts f. The reference is the kernel of the first code folder with float32 (IEEE) products. The results, for
the products of each code (TF32 or float16) and for its float32 products: the largest error of the log sum exp, and the
error of its gradient |code - reference| / |reference|. The float32 products show the equations at the size of a run, with
2 passes over the keys (gates.py has 96 rows and 1 pass).

    python3 negatives_term.py --work /workspace/speed --codes base,c5 --setups align,real,contrastive --out term.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

import setups

SEED = 20260520


def capture(c, spec, work):
    """The arguments (anchor, key, pad, tau) of each call of loss.xs_lse in one step."""
    run = c.train.parse_args(spec["flags"].split())
    if "batches" in spec:
        batch = torch.load(work / spec["batches"])[0]
    else:
        batch = next(c.data.batches(run.batch_size, run.mix, run.arma_ratio, run.composite_ratio, run.crossfade_ratio,
                                    run.triplets, seed=SEED, window=run.window))
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    model, _ = c.train.build(run, device)
    model.load_state_dict(torch.load(work / spec["save"], map_location=device))
    calls, xs_lse = [], c.loss.xs_lse
    c.loss.xs_lse = lambda *a: calls.append([t.cpu() if torch.is_tensor(t) else t for t in a]) or xs_lse(*a)
    x, freq, seas = (c.model.to_device(t, device) for t in batch[:3])
    series = c.model.Series(*batch[3:], device) if run.covariates else None
    with torch.no_grad():
        c.train.latent_objective(model.train(), c.train.sign_flip(x), freq, seas, None, None, run, series)
    return calls


def forward(kernels, args, float32):
    """(lse, mean) of kernels.series_lse_forward, with the products of the code or with float32 products."""
    if not hasattr(kernels, "SERIES_DTYPE"):                       # the code before the change
        return kernels.series_lse_forward(*args, **({"precision": "ieee"} if float32 else {}))
    if float32:
        kernels.SERIES_DTYPE = torch.float32
    out = kernels.series_lse_forward(*args)
    kernels.SERIES_DTYPE = torch.float16
    return out


def one(args, code, setup, folder):
    c, spec = setups.load_code(args.work / "code" / code), setups.SETUPS[setup]
    inputs, reference, rows = folder / f"{setup}.pt", folder / f"{setup}_reference.pt", []
    if not inputs.exists():
        torch.save(capture(c, spec, args.work), inputs)
    kept = torch.load(reference) if reference.exists() else {}
    for i, (anchor, key, pad, tau) in enumerate(torch.load(inputs)):
        anchor, key, pad = anchor.cuda(), key.cuda(), pad.cuda()
        real = ~pad[:, :anchor.shape[1]]
        for t in [tau] + [0.3, 0.1] * (i == 0):
            for float32 in (True, False):
                lse, mean = (v[real] for v in forward(c.kernels, (anchor, key, pad, t), float32))
                if (i, t) not in kept:
                    kept[i, t] = (lse.cpu(), mean.cpu())
                lse0, mean0 = (v.cuda() for v in kept[i, t])
                rows.append(dict(code=code, setup=setup, anchors="hf"[i], tau=t, float32=float32,
                                 lse=float((lse - lse0).abs().max()), gradient=float((mean - mean0).norm() / mean0.norm())))
    torch.save(kept, reference)
    for r in rows:
        print(f"{code:<6}{setup:<13}anchors {r['anchors']}, tau {r['tau']:<4} {'float32 products' if r['float32'] else 'its products':<17}"
              f" log sum exp {r['lse']:.1e}, gradient {r['gradient']:.1e}", flush=True)
    (folder / f"{code}_{setup}.json").write_text(json.dumps(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/workspace/speed"))
    p.add_argument("--codes", required=True, help="the first one gives the reference and the latents")
    p.add_argument("--setups", default="align,real,contrastive")
    p.add_argument("--out", required=True)
    p.add_argument("--one")
    args = p.parse_args()
    folder = args.work / "term"
    folder.mkdir(exist_ok=True)
    if args.one:
        return one(args, *args.one.split(":"), folder)
    rows = []
    for setup in args.setups.split(","):
        for code in args.codes.split(","):
            subprocess.run([sys.executable, __file__, "--one", f"{code}:{setup}"] + sys.argv[1:], check=True,
                           stderr=subprocess.DEVNULL)
            rows += json.loads((folder / f"{code}_{setup}.json").read_text())
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
