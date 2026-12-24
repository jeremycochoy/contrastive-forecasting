"""The loss parts and the gradients of one training step from a fixed seed and a fixed batch (#513, implement brief
round 7), to compare 2 code folders.

The step is that of train.main: the sign flip, the mixup, latent_objective and the backward. The model starts from
--backbone (a save of train.py), else from the init of the seed. --precision fp32 runs the old code with no bf16: the
difference of bf16 and fp32 is the scale of the bf16 rounding.

    python3 parity_step.py --code <folder> --batch-file batch.pt --rows 64 --backbone X.pth --out old.pt
    python3 parity_step.py --compare old.pt new.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096"]
SEED = 20260520


def one_step(train, M, args, rows, batch_file, backbone, precision, device):
    """{loss, terms, grads} of one step."""
    run = train.parse_args(RUN + ["--loss", args.loss, "--batch-size", str(rows), "--device", device]
                           + args.extra.split())
    if precision:
        run.precision = precision
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, opt = train.build(run, torch.device(device))
    if backbone:
        model.load_state_dict(torch.load(backbone, map_location=device))
    x, freq, seas = (t[:rows].to(device) for t in torch.load(batch_file))
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model.train()
    opt.zero_grad()
    x = train.sign_flip(x)
    x, freq_embs, seas_embs, mix = train.mixup(x, freq, seas, model, run.mixup_p)
    loss, terms, pad = train.latent_objective(model, x, freq, seas, freq_embs, seas_embs, run)
    loss.backward()
    grads = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
    return dict(loss=loss.item(), terms={k: float(v) for k, v in terms.items()}, grads=grads,
                mixup=mix is not None, rows=rows, precision=precision or run.precision, extra=args.extra)


def compare(a_path, b_path):
    """The largest differences of b against a."""
    a, b = torch.load(a_path), torch.load(b_path)
    print(f"{a_path} ({a['precision']}) against {b_path} ({b['precision']}), {a['rows']} rows, mixup {a['mixup']}")
    print(f"{'loss part':<14}{'a':>14}{'b':>14}{'relative difference':>22}")
    for k in ["loss"] + list(a["terms"]):
        va, vb = (a[k], b[k]) if k == "loss" else (a["terms"][k], b["terms"][k])
        print(f"{k:<14}{va:>14.7g}{vb:>14.7g}{abs(vb - va) / max(abs(va), 1e-30):>22.3e}")
    assert set(a["grads"]) == set(b["grads"]), "the 2 steps give gradients to different parameters"
    rel = {n: float((b["grads"][n] - g).norm() / g.norm().clamp_min(1e-30)) for n, g in a["grads"].items()}
    flat = lambda d: torch.cat([t.flatten().double() for t in d.values()])
    ga, gb = flat(a["grads"]), flat(b["grads"])
    worst = sorted(rel.items(), key=lambda kv: -kv[1])[:5]
    print(f"gradients: {len(rel)} tensors, all together: |b - a| / |a| = {float((gb - ga).norm() / ga.norm()):.3e}, "
          f"cosine {float(torch.nn.functional.cosine_similarity(ga, gb, dim=0)):.8f}")
    print("largest |b - a| / |a| of one tensor: " + ", ".join(f"{n} {r:.3e}" for n, r in worst))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--compare", nargs=2, help="2 files of this script")
    p.add_argument("--code")
    p.add_argument("--batch-file")
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--backbone", help="a save of train.py, else the init of the seed")
    p.add_argument("--loss", choices=("align", "contrastive"), default="align")
    p.add_argument("--precision", choices=("bf16", "fp32"))
    p.add_argument("--extra", default="", help="more flags of train.py, separated by spaces")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out")
    args = p.parse_args()
    if args.compare:
        return compare(*args.compare)
    sys.path.insert(0, str(Path(args.code).resolve()))
    import model as M
    import train
    result = one_step(train, M, args, args.rows, args.batch_file, args.backbone, args.precision, args.device)
    result["code"] = args.code
    torch.save(result, args.out)
    print(f"{args.out}: loss {result['loss']:.7g}, " + ", ".join(f"{k} {v:.7g}" for k, v in result["terms"].items()))


if __name__ == "__main__":
    main()
