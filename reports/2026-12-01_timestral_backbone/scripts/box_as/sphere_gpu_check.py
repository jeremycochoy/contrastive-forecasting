"""cf#513, 2026-12-21 (run_box_as_sphere_brief.md, cf-513as): check 3 of the brief on the GPU, before the start of a sphere run.
The check of the orchestrator (13:4x UTC, after the change of the query tokens): on a real batch, each context token at the input
of the forecaster and each f has the norm sqrt(width) = 16. The query tokens and e reach their layers with no change. One step
from init gives finite gradients and finite AdamW states.

The script builds the model and the stream as train.main does (the same seeds, the same order: the stream, then train.build, with
torch.compile as in the run), takes the first batch, and runs:
  pass A, from init: one training step (latent_objective, backward, AdamW step, EMA update) with recorders:
    - e: the output of input_to_latent. The input of the first encoder layer must equal e (torch.equal), in the student and in
      the teacher.
    - the forecaster (run_forecaster): its input tokens [N, S, H] with n_ctx. Each context token at the norm 16. The query tokens
      equal forecast_query (torch.equal). Its output f: each token of a query token in a forecast block (active of
      tiled_queries) at the norm 16. A query token outside the blocks reads only zeros at init (forecast_query is 0, and its
      mask keeps it apart), so its f is 0: no loss, no head and no score reads it. The script counts these tokens apart.
    - SIGReg: the token norms of its inputs (e and h).
    - after the backward: the count of parameters with a non-finite gradient. After the step: the count of AdamW states (exp_avg,
      exp_avg_sq) with a non-finite value, the gradient norm and the largest exp_avg_sq of forecast_query.
  pass B, a forward with other weights, so each test can fail: random scales of the RMSNorms at the end of the encoder (student and
    teacher) and of the forecaster (U(0.5, 1.5)), and a random forecast_query (norm 5). At init, the RMSNorm scales are 1, so h
    has the norm 16 with no sphere (up to the epsilon), and forecast_query is 0, so a query token on the sphere stays 0. Pass B
    gives h and the query tokens other norms. The same tests as pass A.
  roll_out (score.py, the Timestral decode): a model with no torch.compile (the same flags), the random scales and forecast_query
    of pass B, encode of 2 rows of the batch, then roll_out of 2 forecast blocks with full_context: each context token of each pass
    at the norm 16 (also the fed-back latents), the query tokens equal forecast_query, each output at the norm 16.
The last line is "sphere_gpu_check: PASS" or "sphere_gpu_check: FAIL: <the failed tests>".
    CUDA_VISIBLE_DEVICES=<GPU> python3 sphere_gpu_check.py <code folder> [--hub] -- <the FLAGS of run.env>
--hub: the Hub stream in place of --data-root (a test of this script before the local copy is complete).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

argv = sys.argv[1:]
cut = argv.index("--")
p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("--hub", action="store_true")
a = p.parse_args(argv[:cut])
flags = argv[cut + 1:]
sys.path.insert(0, a.code)
os.chdir(a.code)
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402

t0 = time.time()
args = train.parse_args(flags)
if a.hub:
    args.data_root = None
if args.arch != "timestral" or args.latent_sphere != "true":
    raise SystemExit(f"FAIL: the flags give arch {args.arch}, latent_sphere {args.latent_sphere}")
L.KERNELS = args.kernels
device = torch.device("cuda")
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
np.random.seed(args.seed)
shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
              crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
rows = data.step_rows(args.batch_size, **shares)
batches = data.batches(args.batch_size, **shares, seed=args.seed, position=train.seed_position(rows, [0, 0]),
                       index=args.data_index, root=args.data_root, channels=args.channels, window=args.window,
                       covariates=args.covariates, missing=args.missing)
model, opt = train.build(args, device)
R = math.sqrt(args.width)
print(f"code {a.code}; torch {torch.__version__}; GPU {torch.cuda.get_device_name(0)}; compile {args.compile}; "
      f"data_root {args.data_root}; width {args.width} (the norm sqrt(width) = {R:g}); sphere_on {model.sphere_on}; "
      f"buffer transformer.latent_sphere: {'latent_sphere' in dict(model.transformer.named_buffers())}")
fails = []


def check(label, ok, detail):
    print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        fails.append(label)


class Rec(torch.nn.Module):
    """A layer with a recorder of its first input (the first call of each pass)."""

    def __init__(self, inner, store, key):
        super().__init__()
        self.inner, self.store, self.key = inner, store, key

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)

    def forward(self, x, *rest, **kw):
        if self.key not in self.store:
            self.store[self.key] = x.detach().clone()
        return self.inner(x, *rest, **kw)


store, calls, sig = {}, [], []


def tol(t):
    return 1e-3 if t.dtype == torch.float32 else 0.125


def norm_dev(t):
    """(the largest |norm - R| over the tokens, the count of tokens, the dtype)."""
    n = t.float().norm(dim=-1)
    return float((n - R).abs().max()), n.numel(), str(t.dtype).replace("torch.", "")


def recorder(fn, model_):
    def run_forecaster(*rest, **kw):
        out = fn(*rest, **kw)
        x = rest[0]
        n_ctx = rest[3] if len(rest) > 3 else kw.get("n_ctx")
        ctx = x if n_ctx is None else x[:, :n_ctx]
        q = None if n_ctx is None else x[:, n_ctx:]
        fq = getattr(model_.transformer, "forecast_query", None)
        calls.append(dict(
            shape=tuple(x.shape), n_ctx=n_ctx, ctx=norm_dev(ctx.detach()), f=norm_dev(out.detach()), f_tol=tol(out),
            f_out=out.detach().clone(),
            ctx_tol=tol(ctx),
            q_equal=None if q is None or fq is None else bool(torch.equal(q.detach(), fq.detach().to(q.dtype).expand_as(q))),
            q_norm=None if q is None else float(q.detach().float().norm(dim=-1).mean())))
        return out
    return run_forecaster


def tiled_rec(fn):
    """tiled_queries of the training step: its output active [N, T] (the query tokens in a forecast block) goes to the last
    forecaster call."""
    def tiled_queries(*rest, **kw):
        out = fn(*rest, **kw)
        if calls:
            calls[-1]["active"] = out[2].detach().to(calls[-1]["f_out"].device)
        return out
    return tiled_queries


def sigreg_rec(fn):
    def sigreg(z, pad, *rest, **kw):
        n = z.detach().float().norm(dim=-1)
        sig.append((tuple(z.shape), float(n.min()), float(n.mean()), float(n.max()),
                    float(((n - R).abs() < 1e-3).float().mean())))
        return fn(z, pad, *rest, **kw)
    return sigreg


tl = model.transformer
hooks = [tl.input_to_latent.register_forward_hook(lambda m, i, o: store.setdefault("e", o.detach().clone())),
         model.teacher_input_to_latent.register_forward_hook(lambda m, i, o: store.setdefault("e_t", o.detach().clone()))]
tl.encoder_layers[0] = Rec(tl.encoder_layers[0], store, "enc_in")
model.teacher_encoder_layers[0] = Rec(model.teacher_encoder_layers[0], store, "enc_in_t")
model.run_forecaster = recorder(model.run_forecaster, model)
model.tiled_queries = tiled_rec(model.tiled_queries)
L.sigreg = sigreg_rec(L.sigreg)

batch = next(batches)
x, freq_ids, seas_ids = (M.to_device(t, device) for t in batch[:3])
series = M.Series(*batch[3:], device) if args.covariates else None
if series is not None:
    c = data.role_counts(batch[3][:rows["real"]], batch[4][:rows["real"]])
    print(f"first batch: {c['target']} target rows, {c['past_covariate']} past covariate rows, {c['padding']} padding rows "
          f"of the {rows['real']} GiftEvalPretrain rows")
x = train.sign_flip(x)
x, freq_embs, seas_embs, mix = train.mixup(x, freq_ids, seas_ids, model, args.mixup_p)
print(f"x {tuple(x.shape)}, mixup {'yes' if mix is not None else 'no'}; the build and the stream took {time.time() - t0:.0f} s")


def report(tag):
    """The tests of one pass from store, calls and sig."""
    for key, ekey, who in (("enc_in", "e", "student"), ("enc_in_t", "e_t", "teacher")):
        e, xin = store.get(ekey), store.get(key)
        if e is None or xin is None:
            check(f"{tag}: e reaches the first encoder layer with no change ({who})", False, "no record")
            continue
        B, T, C, H = e.shape
        want = e.permute(0, 2, 1, 3).reshape(B * C, T, H)
        same = xin.shape == want.shape and bool(torch.equal(xin, want))
        en = e.float().norm(dim=-1)
        check(f"{tag}: e reaches the first encoder layer with no change ({who})", same,
              f"e {tuple(e.shape)} {str(e.dtype).replace('torch.', '')}, its token norms {float(en.min()):.3f} to "
              f"{float(en.max()):.3f} (mean {float(en.mean()):.3f}); the input of the first encoder layer "
              f"{tuple(xin.shape)}: {'equal to e' if same else 'NOT equal to e, largest difference ' + format(float((xin.float() - want.float()).abs().max()) if xin.shape == want.shape else float('nan'), '.3e')}")
    if not calls:
        check(f"{tag}: the forecaster", False, "no call of run_forecaster")
        return
    for i, cl in enumerate(calls):
        name = f"{tag}: forecaster call {i + 1} (input {cl['shape']}, n_ctx {cl['n_ctx']})"
        dev, n, dt = cl["ctx"]
        check(f"{name}: each context token at the norm {R:g}", dev <= cl["ctx_tol"],
              f"{n:,} context tokens ({dt}), largest |norm - {R:g}| {dev:.2e} (tolerance {cl['ctx_tol']:g})")
        if cl["q_equal"] is not None:
            check(f"{name}: the query tokens reach the first forecaster layer with no change", cl["q_equal"],
                  f"query tokens {'equal' if cl['q_equal'] else 'NOT equal'} to forecast_query, their mean norm "
                  f"{cl['q_norm']:.4f}")
        dev, n, dt = cl["f"]
        act = cl.get("active")
        if act is not None and act.shape == cl["f_out"].shape[:2]:
            fa, fi = cl["f_out"][act], cl["f_out"][~act]
            da = float((fa.float().norm(dim=-1) - R).abs().max()) if fa.numel() else float("nan")
            ni = fi.float().norm(dim=-1)
            check(f"{name}: each f of a query token in a forecast block at the norm {R:g}", fa.numel() > 0 and da <= cl["f_tol"],
                  f"{fa.shape[0]:,} tokens of f in a block ({dt}), largest |norm - {R:g}| {da:.2e} (tolerance {cl['f_tol']:g}); "
                  f"the {fi.shape[0]:,} query tokens outside the blocks (no loss reads them): {int((ni == 0).sum()):,} with f = 0, "
                  f"{int(((ni - R).abs() <= cl['f_tol']).sum()):,} at the norm {R:g}; all {n:,} tokens: largest |norm - {R:g}| {dev:.2e}")
        else:
            check(f"{name}: each f at the norm {R:g}", dev <= cl["f_tol"],
                  f"{n:,} tokens of f ({dt}), largest |norm - {R:g}| {dev:.2e} (tolerance {cl['f_tol']:g})")
    for shape, lo, mean, hi, share in sig:
        print(f"{tag}: SIGReg input {shape}: token norms {lo:.3f} to {hi:.3f} (mean {mean:.3f}); share at the norm {R:g} "
              f"(within 1e-3): {share:.4f}")


# Pass A: one training step from init, as the step 1 of train.main.
step = 1
lr = train.lr_at(step, args)
for g in opt.param_groups:
    g["lr"] = lr * g.get("lr_mult", 1.0)
model.train()
opt.zero_grad()
loss, terms, pad = train.latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args, series)
loss.backward()
loss_val, terms_h, clean = train.host_values(loss, terms, pad)
print(f"pass A: loss {loss_val:.6f}; terms " + ", ".join(f"{k} {float(v):.5f}" for k, v in terms_h.items()))
report("pass A")
for cl in calls:
    cl.pop("f_out", None)
    cl.pop("active", None)
bad_grad = [n for n, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
n_grad = sum(1 for _, q in model.named_parameters() if q.grad is not None)
fq = tl.forecast_query if hasattr(tl, "forecast_query") else None
fq_grad = float(fq.grad.norm()) if fq is not None and fq.grad is not None else float("nan")
check("pass A: finite gradients after one step from init", math.isfinite(loss_val) and not bad_grad,
      f"loss {loss_val:.6f}; {len(bad_grad)} of {n_grad} parameters with a non-finite gradient"
      + (f" ({', '.join(bad_grad[:6])})" if bad_grad else "") + f"; the gradient norm of forecast_query {fq_grad:.3e}")
opt.step()
model.update_teacher(train.ema_tau_at(step, args))
states = [(n, k, v) for n, q in model.named_parameters() if q in opt.state for k, v in opt.state[q].items() if torch.is_tensor(v)
          and v.numel() > 1]
bad_state = [f"{n}.{k}" for n, k, v in states if not torch.isfinite(v).all()]
fq_sq = float(opt.state[fq]["exp_avg_sq"].max()) if fq is not None and fq in opt.state else float("nan")
check("pass A: finite AdamW states after one step from init", not bad_state,
      f"{len(bad_state)} of {len(states)} AdamW states (exp_avg, exp_avg_sq) with a non-finite value"
      + (f" ({', '.join(bad_state[:6])})" if bad_state else "")
      + f"; forecast_query: L2 norm {float(fq.norm()) if fq is not None else float('nan'):.3e} after the step, "
        f"its largest exp_avg_sq {fq_sq:.3e}")
peak = torch.cuda.max_memory_allocated() / 2 ** 20
del loss, terms, pad
opt.zero_grad(set_to_none=True)
torch.cuda.empty_cache()

# Pass B: other weights, a forward only (the same compiled passes, no backward).
gen = torch.Generator(device="cpu").manual_seed(20261221)
with torch.no_grad():
    for norm in (tl.encoder_norm, model.teacher_encoder_norm, tl.forecaster_norm):
        norm.scale.copy_((0.5 + torch.rand(norm.scale.shape, generator=gen)).to(norm.scale))
    if fq is not None:
        r = torch.randn(fq.shape, generator=gen)
        fq.copy_((5.0 * r / r.norm()).to(fq))
store.clear()
calls.clear()
sig.clear()
loss, terms, pad = train.latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args, series)
print(f"pass B: loss {float(loss):.6f} (random RMSNorm scales of the encoder, the teacher and the forecaster; forecast_query of "
      f"norm {float(fq.norm()) if fq is not None else float('nan'):.3f})")
report("pass B")
scales = {n: m.scale.detach().clone() for n, m in (("encoder_norm", tl.encoder_norm), ("forecaster_norm", tl.forecaster_norm))}
fq_b = fq.detach().clone() if fq is not None else None
del loss, terms, pad
torch.cuda.empty_cache()

# roll_out: an eager model (no torch.compile) with the weights of pass B in the parts the check reads.
try:
    for hk in hooks:
        hk.remove()
    args_e = train.parse_args(flags + ["--compile", "false"]) if "--compile" not in flags else args
    if a.hub:
        args_e.data_root = None
    torch.manual_seed(args.seed)
    m2, _ = train.build(args_e, device)
    with torch.no_grad():
        m2.transformer.encoder_norm.scale.copy_(scales["encoder_norm"])
        m2.transformer.forecaster_norm.scale.copy_(scales["forecaster_norm"])
        if fq_b is not None:
            m2.transformer.forecast_query.copy_(fq_b)
    m2.eval()
    calls.clear()
    m2.run_forecaster = recorder(m2.run_forecaster, m2)
    with torch.no_grad():
        x2 = x[:2]
        x_norm = m2.rev_norm(x2)
        zero_pad = M.patch_padding(m2.rev_norm.pad_mask, m2.W)
        xr = m2.inputs(x_norm, freq_ids[:2], seas_ids[:2], None, None, pad=m2.rev_norm.pad_mask)
        h, _ = m2.encode(xr, zero_pad)
        B2, T2, C2, H2 = h.shape
        hf = h.permute(0, 2, 1, 3).reshape(B2 * C2, T2, H2)
        real = ~zero_pad.permute(0, 2, 1).reshape(B2 * C2, T2)
        steps = 2 * m2.block_size if m2.query_tokens else 4
        out = m2.roll_out(hf, real, steps, None, True)
    dev_out, n_out, dt_out = norm_dev(out)
    print(f"roll_out: h {tuple(hf.shape)}, {steps} steps with full_context, {len(calls)} forecaster passes, output "
          f"{tuple(out.shape)}")
    ok_ctx = all(cl["ctx"][0] <= cl["ctx_tol"] for cl in calls)
    check("roll_out: each context token of each pass at the norm 16 (also the fed-back latents)", ok_ctx and len(calls) > 0,
          "; ".join(f"pass {i + 1}: {cl['ctx'][1]:,} context tokens, largest |norm - {R:g}| {cl['ctx'][0]:.2e}"
                    for i, cl in enumerate(calls)))
    qs = [cl["q_equal"] for cl in calls if cl["q_equal"] is not None]
    check("roll_out: the query tokens reach the forecaster with no change", all(qs) and len(qs) == len(calls),
          f"{sum(qs)} of {len(calls)} passes with the query tokens equal to forecast_query")
    check("roll_out: each output at the norm 16", dev_out <= tol(out),
          f"{n_out:,} output tokens ({dt_out}), largest |norm - {R:g}| {dev_out:.2e}")
except Exception as exc:  # noqa: BLE001 - the roll_out part reports its error as a failed test
    check("roll_out", False, f"did not run: {type(exc).__name__}: {str(exc)[:300]}")
print(f"peak GPU memory of pass A: {peak:,.0f} MiB (torch.cuda.max_memory_allocated); time {time.time() - t0:.0f} s")
print(f"sphere_gpu_check: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
