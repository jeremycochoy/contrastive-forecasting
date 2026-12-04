"""The loss parts, the gradients and the weights after one optimizer update of one training step from a save, a fixed
seed and a fixed batch, to compare 2 code folders (cf#513, run brief round 5: Sol's parity check at the switch).

A copy of scripts/speed/parity_step.py of 0ea3a758 with the update of train.main added: after the backward, AdamW
loads the optimizer file of the save, takes the lr of the step after the save, and makes one step. Then the EMA
update of the teacher. --precision fp32 runs the old code with no bf16: the difference of bf16 and fp32 is the scale
of the bf16 rounding.

    python3 parity_update.py --code <folder> --batch-file batch.pt --rows 256 --loss contrastive \
        --backbone <save>.pth --out old.pt
    python3 parity_update.py --compare old.pt new.pt
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096"]
SEED = 20260520


def one_step(train, args, rows, batch_file, backbone, precision, device):
    """{loss, terms, grads, before, after} of one step and its update."""
    run = train.parse_args(RUN + ["--loss", args.loss, "--batch-size", str(rows), "--device", device]
                           + args.extra.split())
    if precision:
        run.precision = precision
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, opt = train.build(run, torch.device(device))
    model.load_state_dict(torch.load(backbone, map_location=device))
    state = torch.load(backbone[:-4] + "_optimizer.pth", map_location=device, weights_only=False)
    opt.load_state_dict(state["optimizer_state_dict"])
    step = state["step"] + 1
    batch = torch.load(batch_file)
    x, freq, seas = (t[:rows].to(device) for t in batch)
    batch_md5 = hashlib.md5(b"".join(t[:rows].contiguous().numpy().tobytes() for t in batch)).hexdigest()
    before = {n: p.detach().float().cpu().clone() for n, p in model.state_dict().items()}
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    lr = train.lr_at(step, run)
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_mult", 1.0)
    model.train()
    opt.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    x = train.sign_flip(x)
    x, freq_embs, seas_embs, mix = train.mixup(x, freq, seas, model, run.mixup_p)
    loss, terms, pad = train.latent_objective(model, x, freq, seas, freq_embs, seas_embs, run)
    loss.backward()
    grads = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
    opt.step()
    ema_tau = None
    if run.teacher:
        ema_tau = train.ema_tau_at(step, run)
        model.update_teacher(ema_tau)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    after = {n: p.detach().float().cpu() for n, p in model.state_dict().items()}
    return dict(loss=loss.item(), terms={k: float(v) for k, v in terms.items()}, grads=grads, before=before,
                after=after, step=step, lr=lr, ema_tau=ema_tau, mixup=mix is not None, rows=rows,
                precision=precision or run.precision, extra=args.extra, batch_md5=batch_md5,
                kernels=getattr(run, "kernels", "torch (old code)"), compile=getattr(run, "compile", False),
                seconds=seconds, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)


def flat(d, names):
    return torch.cat([d[n].flatten().double() for n in names])


def compare(a_path, b_path):
    """The differences of b against a: the loss parts, the gradients, the weights after the update."""
    a, b = torch.load(a_path), torch.load(b_path)
    print(f"a {a_path} ({a['precision']}, kernels {a['kernels']}, compile {a['compile']}) against b {b_path} "
          f"({b['precision']}, kernels {b['kernels']}, compile {b['compile']})")
    print(f"{a['rows']} rows, batch md5 {a['batch_md5']} / {b['batch_md5']}, mixup {a['mixup']} / {b['mixup']}, "
          f"step {a['step']} / {b['step']}, lr {a['lr']:.6g} / {b['lr']:.6g}, ema_tau {a['ema_tau']} / {b['ema_tau']}")
    print(f"{'loss part':<14}{'a':>14}{'b':>14}{'relative difference':>22}")
    for k in ["loss"] + list(a["terms"]):
        va, vb = (a[k], b[k]) if k == "loss" else (a["terms"][k], b["terms"][k])
        print(f"{k:<14}{va:>14.7g}{vb:>14.7g}{abs(vb - va) / max(abs(va), 1e-30):>22.3e}")
    assert set(a["grads"]) == set(b["grads"]), "the 2 steps give gradients to different parameters"
    names = sorted(a["grads"])
    ga, gb = flat(a["grads"], names), flat(b["grads"], names)
    rel = {n: float((b["grads"][n] - a["grads"][n]).norm() / a["grads"][n].norm().clamp_min(1e-30)) for n in names}
    worst = sorted(rel.items(), key=lambda kv: -kv[1])[:3]
    finite = bool(torch.isfinite(gb).all() and torch.isfinite(ga).all())
    print(f"gradients: {len(names)} tensors, all finite {finite}, all together |b - a| / |a| = "
          f"{float((gb - ga).norm() / ga.norm()):.3e}, cosine {float(torch.nn.functional.cosine_similarity(ga, gb, dim=0)):.8f}")
    print("  largest |b - a| / |a| of one tensor: " + ", ".join(f"{n} {r:.3e}" for n, r in worst))
    assert set(a["after"]) == set(b["after"]), "the 2 models have different state keys"
    keys = sorted(a["after"])
    wa0, wb0 = flat(a["before"], keys), flat(b["before"], keys)
    wa, wb = flat(a["after"], keys), flat(b["after"], keys)
    da, db = wa - wa0, wb - wb0
    print(f"weights before the update: max |b - a| = {float((wb0 - wa0).abs().max()):.3e} (the same save)")
    print(f"weights after one update: max |b - a| = {float((wb - wa).abs().max()):.3e}, |b - a| / |a| = "
          f"{float((wb - wa).norm() / wa.norm()):.3e}, all finite {bool(torch.isfinite(wb).all())}")
    print(f"the update (after - before): |a| / |weights| = {float(da.norm() / wa0.norm()):.3e}; "
          f"|update b - update a| / |update a| = {float((db - da).norm() / da.norm()):.3e}, "
          f"cosine {float(torch.nn.functional.cosine_similarity(da, db, dim=0)):.8f}")
    print(f"time of the step with its update: a {a['seconds']:.2f} s, b {b['seconds']:.2f} s (the first step of each "
          f"process; b compiles if compile); peak torch allocated a {a['peak_allocated_mib']:.0f} MiB, "
          f"b {b['peak_allocated_mib']:.0f} MiB")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--compare", nargs=2, help="2 files of this script")
    p.add_argument("--code")
    p.add_argument("--batch-file")
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--backbone", help="a save of train.py, with its _optimizer.pth")
    p.add_argument("--loss", choices=("align", "contrastive"), default="align")
    p.add_argument("--precision", choices=("bf16", "fp32"))
    p.add_argument("--extra", default="", help="more flags of train.py, separated by spaces")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out")
    args = p.parse_args()
    if args.compare:
        return compare(*args.compare)
    sys.path.insert(0, str(Path(args.code).resolve()))
    import train
    result = one_step(train, args, args.rows, args.batch_file, args.backbone, args.precision, args.device)
    result["code"] = args.code
    torch.save(result, args.out)
    print(f"{args.out}: loss {result['loss']:.7g}, " + ", ".join(f"{k} {v:.7g}" for k, v in result["terms"].items())
          + f"; {result['seconds']:.1f} s, peak allocated {result['peak_allocated_mib']:.0f} MiB")


if __name__ == "__main__":
    main()
