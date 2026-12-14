"""The precision of the series negatives on a save of the running run timestral_w8192_align_rep1c_cov_d2z80k (#513, speed
round 3), on the CPU. The model of the save runs one step on rows of batches_real.pt, with the flags of the run and float32
(IEEE) layers. 3 paths then give L_rep (the constant positive of the run): the code of torch in float64 (the reference),
the float16 kernel of the new code (the code of the run), and the TF32 kernel of the old code (a83d6312). The kernels run
in the interpreter of Triton with the rounding of a GPU (gpu_dots.py, calibrated by calibrate_dots.py). The 3 paths share
the layers and the other terms, thus the errors come from the kernels only.

For each batch:
- the cosines of the series negatives (each real anchor h_t against each real teacher key of the other rows): the mean,
  the 99th percentile and the largest one, on all the rows of the batch (--cosine-rows).
- on its first --rows rows: the relative error of L_rep, of its gradient to h, of its gradient to the weights, and of the
  gradient of the total loss to the weights, for each kernel, against the reference.

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 run_save_precision.py --code <the repository> \
        --old <the code of a83d6312> --work <a folder with batches_real.pt> --save <save> --rows 64 --out <json>
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import gpu_dots
import pair_repeat
import setups

SEED = 20260520
# The command of the run (logs_box/train.log of the run), without its paths and its length.
RUN = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant --window 8192 "
       "--covariates --arma-ratio 0.0303 --composite-ratio 0.0758 --crossfade-ratio 0.0909 --mixup-p 0.3 --seed 1 "
       "--lr 1e-3 --warmup 10000 --schedule linear")
BINS = 20000                      # the bins of the cosines in [-1, 1]: the 99th percentile to 1e-4


def load_old(folder):
    """kernels.py of the old code, as the module old_kernels."""
    spec = importlib.util.spec_from_file_location("old_kernels", folder / "kernels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(c, save, rows):
    """(the flags of the run for ``rows`` rows, the model of the save) on the CPU, with float32 layers."""
    run = c.train.parse_args(RUN.split() + ["--batch-size", str(rows), "--device", "cpu", "--kernels", "torch",
                                            "--compile", "false"])
    run.precision = "fp32"
    torch.manual_seed(SEED)
    model, _ = c.train.build(run, torch.device("cpu"))
    model.load_state_dict(torch.load(save, map_location="cpu"))
    return run, model.train()


def step(c, run, model, batch, seed):
    """(the arguments of L.rep_loss in one step of train.py, the loss without L_rep, the terms)."""
    calls, rep_loss = [], c.loss.rep_loss
    c.loss.rep_loss = lambda *a: calls.append(a) or rep_loss(*a)
    torch.manual_seed(seed)
    x, freq, seas = batch[:3]
    loss, terms, _ = c.train.latent_objective(model, c.train.sign_flip(x), freq, seas, None, None, run,
                                              c.model.Series(*batch[3:], "cpu"))
    c.loss.rep_loss = rep_loss
    return calls[0], loss - run.rep_weight * terms["l_rep"], {k: float(v) for k, v in terms.items()}


def cosines(h, teacher, pad, chunk=1024):
    """(the mean, the 99th percentile, the largest) of the cosines of the series negatives of L_rep."""
    B, T, C, _ = h.shape
    assert C == 1, "the rows of --covariates have one channel"
    real_a, real_k = ~pad[:, :-1, 0], ~pad[:, :, 0]
    anchors, keys = F.normalize(h[:, :-1, 0], dim=-1)[real_a], F.normalize(teacher[:, :, 0], dim=-1)[real_k]
    rows = torch.arange(B)[:, None]
    row_a, row_k = rows.expand(B, T - 1)[real_a], rows.expand(B, T)[real_k]
    hist, total, count, top = torch.zeros(BINS, dtype=torch.float64), 0.0, 0, -1.0
    for s in range(0, len(anchors), chunk):
        values = (anchors[s:s + chunk] @ keys.T)[row_a[s:s + chunk, None] != row_k[None, :]]
        hist += torch.histc(values, BINS, -1.0, 1.0).double()
        total, count, top = total + float(values.double().sum()), count + values.numel(), max(top, float(values.max()))
    p99 = -1.0 + 2.0 * (int(torch.searchsorted(hist.cumsum(0) / count, 0.99)) + 1) / BINS
    return dict(mean=total / count, p99=p99, max=top, pairs=count)


def rep_gradient(c, series, args, dtype):
    """(L_rep, its gradient to h) with ``series`` as the series family (None: the code of torch), in ``dtype``."""
    h, teacher, pad, tau, negatives, positive = args
    xs_lse = c.loss.xs_lse
    c.loss.xs_lse = series or xs_lse
    x = h.detach().to(dtype).clone().requires_grad_(True)
    value = c.loss.rep_loss(x, teacher.detach().to(dtype), pad, tau, negatives, positive)
    grad, = torch.autograd.grad(value, x)
    c.loss.xs_lse = xs_lse
    return float(value), grad.double()


def precision(c, old, run, model, batch, seed):
    """The errors of each kernel against the reference, in one step on ``batch``."""
    args, other, terms = step(c, run, model, batch, seed)
    h = args[0]
    params = [p for p in model.parameters() if p.requires_grad]

    def weights(outputs, grad=None):
        """The gradient of ``outputs`` to the weights, one float64 vector."""
        gs = torch.autograd.grad(outputs, params, grad, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g, p in zip(gs, params)]).double()
    v64, g64 = rep_gradient(c, None, args, torch.float64)
    rep = weights(h, g64.float())
    total = weights(other) + run.rep_weight * rep
    out = dict(terms=terms, l_rep_float64=v64, grad_h=float(g64.norm()), grad_rep=float(rep.norm()),
               grad_total=float(total.norm()), real_anchors=int((~args[2][:, :-1]).sum()))
    for name, series in (("float16", c.kernels.series_lse), ("tf32", old.series_lse)):
        start = time.time()
        v, g = rep_gradient(c, series, args, torch.float32)
        error = weights(h, (g - g64).float()).norm()
        out[name] = dict(value=abs(v / v64 - 1), grad_h=float((g - g64).norm() / g64.norm()),
                         grad_rep=float(error / rep.norm()), grad_total=float(run.rep_weight * error / total.norm()),
                         seconds=round(time.time() - start))
    return out


def table(paths):
    """The table of the --out files: the cosines, then the errors of each kernel and the ratio float16 / TF32."""
    lines = ["batch rows | cosines: mean, 99th percentile, largest | L_rep: value, gradient to h, to the weights | "
             "total: gradient to the weights"]
    for path in paths:
        result = json.loads(path.read_text())
        for i, entry in result["batches"].items():
            if "cosines" in entry:
                cos = entry["cosines"]
                lines.append(f"{i:>5} {result['cosine_rows']:>4} | {cos['mean']:+.4f} {cos['p99']:+.4f} "
                             f"{cos['max']:+.4f} ({cos['pairs']:.2e} pairs)")
            if "precision" in entry:
                e = entry["precision"]
                for name in ("float16", "tf32"):
                    k = e[name]
                    lines.append(f"{i:>5} {result['rows']:>4} | {name:<7} | {k['value']:.1e} {k['grad_h']:.2e} "
                                 f"{k['grad_rep']:.2e} | {k['grad_total']:.2e}")
                ratio = [e["float16"][k] / e["tf32"][k] for k in ("grad_h", "grad_rep", "grad_total")]
                lines.append(f"{i:>5} {result['rows']:>4} | float16 / TF32: gradient to h {ratio[0]:.3f}, L_rep "
                             f"{ratio[1]:.3f}, total {ratio[2]:.3f}. |grad L_rep| / |grad total| = "
                             f"{e['grad_rep'] / e['grad_total']:.2e}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", type=Path, required=True, help="the repository: the code of the run")
    p.add_argument("--old", type=Path, required=True, help="a folder with kernels.py of a83d6312 (TF32 products)")
    p.add_argument("--work", type=Path, required=True, help="a folder with batches_real.pt")
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--rows", type=int, default=16, help="the rows of the step of the gradients (0: none)")
    p.add_argument("--cosine-rows", type=int, default=256,
                   help="the rows of the cosines (0: none): 256 is the batch of the run")
    p.add_argument("--batches", default="0,1", help="the batches of batches_real.pt")
    p.add_argument("--out", type=Path)
    p.add_argument("--table", type=Path, nargs="+", help="print the table of these --out files, then stop")
    args = p.parse_args()
    if args.table:
        return print(table(args.table))
    sys.path.insert(0, str(args.code))
    import data, kernels, loss, model, train  # noqa: E401
    c = SimpleNamespace(data=data, kernels=kernels, loss=loss, model=model, train=train)
    loss.KERNELS = "torch"                   # the layers and the other terms: the code of torch
    gpu_dots.emulate()
    old, spec = load_old(args.old), setups.SETUPS["real"]
    result = dict(save=str(args.save), rows=args.rows, cosine_rows=args.cosine_rows, batches={})
    for rows, key in ((r, k) for r, k in ((args.cosine_rows, "cosines"), (args.rows, "precision")) if r):
        flags = spec["flags"].split() + ["--batch-size", str(rows)]
        cut = torch.load(pair_repeat.cut_batches(c, args.work, spec, rows, flags)) if rows < 256 else \
            torch.load(args.work / spec["batches"])
        run, net = build(c, args.save, rows)
        for i in map(int, args.batches.split(",")):
            entry = result["batches"].setdefault(str(i), {})
            if key == "cosines":
                with torch.no_grad():
                    (h, teacher, pad, *_), _, terms = step(c, run, net, cut[i], SEED + i)
                entry["cosines"] = cosines(h, teacher, pad)
                entry["terms_cosine_rows"] = terms
            else:
                entry["precision"] = precision(c, old, run, net, cut[i], SEED + i)
            print(i, key, json.dumps(entry[key]), flush=True)
            args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
