"""cf#513, 2026-12-21 (the order of the orchestrator for the sphere runs): the checks of the latent sphere of a run, on a
device (the GPU of the run). The model and the loss come from the code folder and the FLAGS of the run (train.build with
--compile false: the same math, and the hooks see each layer). One batch of 8 rows of WINDOW values (random walks):
rows 0 and 1 are one series (a target and a past covariate), the other rows are series of their own.
  c.  One step from init (latent_objective, then backward) gives a finite loss and finite gradients.
  b4. e (the output of input_to_latent) reaches the encoder layers unchanged (the step from init).
At init, the RMSNorm gains of encoder_norm and forecaster_norm are 1, thus h and f have the norm sqrt(width) with no
sphere, and forecast_query is 0, which a sphere keeps at 0. Thus a second step first sets these gains and forecast_query to
random values, and then checks:
  b1. Each context token at the input of the forecaster (layers[0], its first n_ctx tokens) has the norm sqrt(width).
  b2. Each f that is not 0 (the output of run_forecaster: a query token outside the forecast blocks gives 0, and a sphere
      keeps 0 at 0) has the norm sqrt(width).
  b3. The query tokens reach the forecaster unchanged: the last tokens at the input of layers[0] equal forecast_query.
Exit code 0 when all checks give the result of --expect (default: the new sphere, b1 b2 b3 b4 c true).
    python3 sphere_check.py <code folder> <run.env> [--device cuda] [--expect "1 1 1 1 1"] [--window 32768]
"""
import argparse
import math
import subprocess
import sys


def flags(path):
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", path],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("code")
    p.add_argument("env")
    p.add_argument("--device", default="cuda")
    p.add_argument("--expect", default="1 1 1 1 1")
    p.add_argument("--window", type=int)
    a = p.parse_args()
    sys.path.insert(0, a.code)
    import torch
    import model as M
    import timestral_blocks as TB
    import train
    fl = flags(a.env) + ["--compile", "false"]
    if a.window:
        fl += ["--window", str(a.window)]
    args = train.parse_args(fl)
    device = torch.device(a.device)
    torch.manual_seed(0)
    model, _ = train.build(args, device)
    model.train()
    radius = math.sqrt(args.width)
    B, T_raw = 8, args.window
    g = torch.Generator().manual_seed(1)
    x = torch.randn(B, T_raw, 1, generator=g).cumsum(dim=1).to(device)
    ids = torch.zeros(B, dtype=torch.int64, device=device)
    group = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6])
    roles = torch.tensor([TB.ROLE_TARGET, TB.ROLE_PAST_COV] + [TB.ROLE_TARGET] * (B - 2))
    series = M.Series(group, roles, device) if args.covariates else None
    seen = {}

    def first(name):
        def keep(*v):
            seen.setdefault(name, v)
        return keep
    st = model.transformer
    hooks = [st.input_to_latent.register_forward_hook(lambda m, i, o: first("e")(o.detach().clone())),
             st.encoder_layers[0].register_forward_pre_hook(lambda m, i: first("enc_in")(i[0].detach().clone())),
             st.layers[0].register_forward_pre_hook(
                 lambda m, i: first("fc_in")(i[0].detach().clone(), i[4] if len(i) > 4 else None))]
    real = model.run_forecaster

    def run_forecaster(*args_, **kwargs):
        out = real(*args_, **kwargs)
        first("f")(out.detach().clone())
        return out
    model.run_forecaster = run_forecaster
    total, terms, pad = train.latent_objective(model, x, ids, ids, None, None, args, series)
    total.backward()
    grads = [p_.grad for p_ in model.parameters() if p_.grad is not None]
    finite = math.isfinite(float(total)) and all(bool(gr.isfinite().all()) for gr in grads)
    e, = seen["e"]
    enc_in, = seen["enc_in"]
    Bc, T, C, H = e.shape
    e_rows = e.permute(0, 2, 1, 3).reshape(Bc * C, T, H)
    b4 = enc_in.shape == e_rows.shape and bool(torch.equal(enc_in.to(e_rows.dtype), e_rows))
    # the second step: random RMSNorm gains of h and f, and a random forecast_query
    seen.clear()
    with torch.no_grad():
        for norm in (st.encoder_norm, st.forecaster_norm):
            for w in norm.parameters():
                w.copy_(1 + 0.5 * torch.randn(w.shape, generator=g).to(device))
        st.forecast_query.copy_(torch.randn(st.forecast_query.shape, generator=g).to(device))
    model.zero_grad(set_to_none=True)
    train.latent_objective(model, x, ids, ids, None, None, args, series)
    fc_in, n_ctx = seen["fc_in"]
    f, = seen["f"]
    ctx = fc_in[:, :n_ctx].float() if n_ctx is not None else fc_in.float()
    f_norm = f.float().norm(dim=-1)
    ctx_norm, f_live = ctx.norm(dim=-1), f_norm[f_norm > 1e-6]
    tol = 1e-3 * radius
    b1 = bool(((ctx_norm - radius).abs() <= tol).all())
    b2 = len(f_live) > 0 and bool(((f_live - radius).abs() <= tol).all())
    q = fc_in[:, n_ctx:]
    b3 = n_ctx is not None and q.shape[1] > 0 and bool(torch.equal(q, st.forecast_query.to(q.dtype).expand_as(q)))
    for h_ in hooks:
        h_.remove()
    print(f"run {args.run_name}: width {args.width} (sqrt {radius:.4f}), latent_sphere {getattr(args, 'latent_sphere', None)}, "
          f"device {device}, a batch of {B} rows of {T_raw} values (rows 0 and 1: a target and a past covariate)")
    print(f"b1. context tokens at the input of the forecaster ({ctx.shape[0]} rows x {ctx.shape[1]} tokens, random gain of "
          f"encoder_norm): norm min {float(ctx_norm.min()):.5f}, max {float(ctx_norm.max()):.5f}: "
          f"{'norm sqrt(width)' if b1 else 'NOT on the sphere'}")
    print(f"b2. f, the output of run_forecaster ({tuple(f.shape)}, random gain of forecaster_norm): {len(f_live)} rows not 0, "
          f"norm min {float(f_live.min()) if len(f_live) else float('nan'):.5f}, max "
          f"{float(f_live.max()) if len(f_live) else float('nan'):.5f}; {int((f_norm <= 1e-6).sum())} rows 0: "
          f"{'norm sqrt(width)' if b2 else 'NOT on the sphere'}")
    print(f"b3. the query tokens at the input of the forecaster ({q.shape[1]} tokens a row, forecast_query random, norm "
          f"{float(st.forecast_query.float().norm()):.4f}): {'unchanged' if b3 else 'CHANGED'}")
    print(f"b4. e at the input of the encoder layers ({tuple(enc_in.shape)}, e norm mean "
          f"{float(e_rows.float().norm(dim=-1).mean()):.4f}): {'unchanged' if b4 else 'CHANGED'}")
    print(f"c.  one step from init: loss {float(total):.4f}, {len(grads)} gradients: "
          f"{'all finite' if finite else 'NOT FINITE'}")
    got = [b1, b2, b3, b4, finite]
    want = [s == "1" for s in a.expect.split()]
    ok = got == want
    print(("PASS" if ok else "FAIL") + f": b1 b2 b3 b4 c = {' '.join(str(int(v)) for v in got)}, expected {a.expect}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
