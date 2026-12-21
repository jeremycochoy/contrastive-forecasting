"""cf#513, 2026-12-21 (the sphere runs of cf-513ar, the checks of the orchestrator of 13:53 UTC). On the GPU, with the code of the run,
its FLAGS (and --compile false) and its first batch (position 0 of the stream of the local copy):
  1. The norms (tests/test_sphere.py of f2c21236 on the model of the run). Each context token at the input of the first
     forecaster layer and each f (the output of run_forecaster) has the norm sqrt(width) = 16. The query tokens reach the
     first forecaster layer unchanged, and e reaches the first encoder layer unchanged (the student and the teacher). The
     model of this part has random RMSNorm scales and a random query vector, as in the test. Thus no latent has the norm 16
     before the sphere, and the check sees a sphere that is missing or one too many. A pass with no gradient.
  2. One training step from init, as the first step of train.py (the seed of the run, the sign flip, mixup,
     latent_objective, backward, AdamW at the rate of step 1): each gradient and each AdamW state is finite.
The sphere works in fp32 and gives the dtype of its input. The tolerance of the norm is 1e-2 (a token in bf16 has a relative
error near 4e-3). Exit code 0: PASS.
    python3 sphere_check_ar.py <code folder> -- <the FLAGS of the run>
"""
import math
import sys

import numpy as np
import torch

TOL = 1e-2


def main(code, flags):
    sys.path.insert(0, code)
    import data
    import loss as L
    import model as M
    import train
    flags = flags + ([] if "--compile" in flags else ["--compile", "false"])
    args = train.parse_args(flags)
    L.KERNELS = args.kernels
    dev = torch.device("cuda")
    radius = math.sqrt(args.width)
    print(f"latent_sphere {args.latent_sphere}, width {args.width} (radius {radius:g}), query_tokens {args.query_tokens}, "
          f"GPU {torch.cuda.get_device_name(0)}")
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    batches = data.batches(args.batch_size, **shares, seed=args.seed, position=0, index=args.data_index,
                           root=args.data_root, channels=args.channels, window=args.window, covariates=args.covariates,
                           missing=args.missing)
    batch = next(batches)

    def inputs():
        x, f_ids, s_ids = (M.to_device(t, dev) for t in batch[:3])
        return x, f_ids, s_ids, (M.Series(*batch[3:], dev) if args.covariates else None)

    fails = []

    def check(label, ok, detail):
        print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
        if not ok:
            fails.append(label)

    # 1. the norms
    torch.manual_seed(args.seed)
    model, _ = train.build(args, dev)
    print(f"the model: sphere_on {model.sphere_on}, buffer transformer.latent_sphere "
          f"{'transformer.latent_sphere' in model.state_dict()}")
    with torch.no_grad():
        for norm in (model.transformer.encoder_norm, model.transformer.forecaster_norm, model.teacher_encoder_norm):
            norm.scale.uniform_(0.5, 1.5)
        model.transformer.forecast_query.normal_(std=0.1)
    model.train()
    seen, read, given, run = {}, [], [], model.run_forecaster

    def first_output(key):   # a hook that returns None changes no output
        def hook(module, a, out):
            seen.setdefault(key, out)
        return hook

    def first_input(key):   # a pre-hook that returns None changes no input
        def hook(module, a):
            seen.setdefault(key, a[0])
        return hook

    def append_input(module, a):
        read.append(a[0])

    hooks = []
    for name, emb, layers in (("student", model.transformer.input_to_latent, model.transformer.encoder_layers),
                              ("teacher", model.teacher_input_to_latent, model.teacher_encoder_layers)):
        hooks.append(emb.register_forward_hook(first_output(f"{name} e")))
        hooks.append(layers[0].register_forward_pre_hook(first_input(f"{name} x")))
    hooks.append(model.transformer.layers[0].register_forward_pre_hook(append_input))
    model.run_forecaster = lambda *a, **k: given.append(run(*a, **k)) or given[-1]
    x, f_ids, s_ids, series = inputs()
    with torch.no_grad():
        train.latent_objective(model, x, f_ids, s_ids, None, None, args, series)
    for h in hooks:
        h.remove()
    del model.run_forecaster
    for name in ("student", "teacher"):
        e, xin = seen[f"{name} e"], seen[f"{name} x"]
        B, T, C, H = e.shape
        same = torch.equal(xin, e.permute(0, 2, 1, 3).reshape(B * C, T, H))
        n = e.detach().double().norm(dim=-1)
        check(f"e of the {name} reaches the first encoder layer unchanged", same,
              f"e {tuple(e.shape)} {e.dtype}, its norms {float(n.min()):.3f} to {float(n.max()):.3f} (not all {radius:g})")
    check("one pass of the forecaster", len(read) == 1 and len(given) == 1, f"{len(read)} inputs, {len(given)} outputs")
    tokens = read[0]
    T = tokens.shape[1] // 2
    ctx, qry = tokens[:, :T], tokens[:, T:]
    n = ctx.detach().double().norm(dim=-1)
    zero = n == 0
    dev_ctx = float(((n[~zero] - radius).abs() / radius).max())
    check(f"each context token at the input of the forecaster has the norm {radius:g}", dev_ctx <= TOL,
          f"{int((~zero).sum()):,} tokens ({ctx.dtype}), norms {float(n[~zero].min()):.4f} to {float(n[~zero].max()):.4f}, "
          f"the largest relative gap {dev_ctx:.2e}; tokens of 0 (the sphere keeps 0 at 0): {int(zero.sum()):,}")
    query = model.transformer.forecast_query.detach().to(qry.dtype)
    check("the query tokens reach the first forecaster layer unchanged", torch.equal(qry, query.expand(len(qry), T, -1)),
          f"{len(qry) * T:,} query tokens, the norm of forecast_query {float(query.double().norm()):.4f} (not {radius:g})")
    f = given[0]
    nf = f.detach().double().norm(dim=-1)
    dev_f = float(((nf - radius).abs() / radius).max())
    check(f"each f has the norm {radius:g}", dev_f <= TOL,
          f"f {tuple(f.shape)} {f.dtype}, norms {float(nf.min()):.4f} to {float(nf.max()):.4f}, the largest relative gap "
          f"{dev_f:.2e}")
    del model, seen, read, given, tokens, ctx, qry, f
    torch.cuda.empty_cache()
    # 2. one training step from init
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    model, opt = train.build(args, dev)
    for g in opt.param_groups:
        g["lr"] = train.lr_at(1, args) * g.get("lr_mult", 1.0)
    model.train()
    opt.zero_grad()
    x, f_ids, s_ids, series = inputs()
    x = train.sign_flip(x)
    x, f_embs, s_embs, mix = train.mixup(x, f_ids, s_ids, model, args.mixup_p)
    loss, terms, pad = train.latent_objective(model, x, f_ids, s_ids, f_embs, s_embs, args, series)
    loss.backward()
    grads = [(n_, p.grad) for n_, p in model.named_parameters() if p.grad is not None]
    bad = [n_ for n_, g in grads if not bool(g.isfinite().all())]
    check("one step from init: finite loss and gradients", math.isfinite(float(loss)) and not bad,
          f"loss {float(loss):.4f}, {len(grads)} gradients, not finite: {bad[:5] or 'none'}")
    opt.step()
    states = [(id(p), s) for p, s in opt.state.items()]
    bad = [i for i, s in states if not all(bool(v.isfinite().all()) for v in s.values() if torch.is_tensor(v))]
    q = opt.state[model.transformer.forecast_query]
    check("one step from init: finite AdamW states", states and not bad,
          f"{len(states)} states, not finite: {len(bad)}; forecast_query: grad max {float(model.transformer.forecast_query.grad.abs().max()):.3e}, "
          f"exp_avg_sq max {float(q['exp_avg_sq'].max()):.3e}")
    print(f"peak GPU memory of the check: {torch.cuda.max_memory_allocated() / 2**20:,.0f} MiB")
    print("PASS" if not fails else "FAIL: " + ", ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    cut = sys.argv.index("--")
    sys.exit(main(sys.argv[1], sys.argv[cut + 1:]))
