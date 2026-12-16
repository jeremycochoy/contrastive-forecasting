"""The GPU check of round 4 of --covariates (#513, scripts/covariates/grad_check.py) for the runs of cf-513am, with the rules
of Timestral for the values that are not observed (code bbe02011, the order of the orchestrator of about 19:43 UTC on
2026-12-16). The changes to grad_check.py:
  - the model and the AdamW come from the FLAGS of a run (after "--"), with --compile false. A new --arch timestral run
    has missing="timestral": the script checks it.
  - a step reads 8 rows of the window of the run: 4 series of a target and a past covariate (random walks). In each
    series, the target starts late, the covariate starts late, the covariate is zeros only, or the 2 rows start at
    patch 0. A late row starts at a random patch from 1 to 200, and NaN fills its left part (the left padding of the
    new rules: with zeros, a row has no late start). A covariate of zeros only keeps its zeros (a finite 0 is a value).
  - the output: the largest gradient and the largest exp_avg_sq of forecast_query over the steps, the first step with
    a state of AdamW or a loss that is not finite, and the states at the last step.

    [GC_CASES=0,1,2,3] python3 grad_check_w32k.py <code folder> <steps> -- <the FLAGS of the run>
"""
import math
import os
import sys

import torch

# GC_CASES (optional, for a breakdown): the cases of the rows, comma-separated (0: no late row, 1: a late target, 2: a late
# covariate, 3: a covariate of zeros only). Default: all 4.
CASES = tuple(int(c) for c in os.environ.get("GC_CASES", "0,1,2,3").split(","))


def rows(gen, window, patch, cases=(0, 1, 2, 3)):
    """x [8, window, 1]: 4 series of a target and a past covariate, each with a case of its own (one of ``cases``)."""
    x = torch.randn(8, window, 1, generator=gen).cumsum(1) + 50.0
    for k in range(4):
        case, start = int(torch.randint(4, (1,), generator=gen)), int(torch.randint(1, 201, (1,), generator=gen))
        case = cases[case % len(cases)]
        if case == 1:
            x[2 * k, :patch * start] = math.nan       # the target starts late
        elif case == 2:
            x[2 * k + 1, :patch * start] = math.nan   # the covariate starts late
        elif case == 3:
            x[2 * k + 1] = 0.0                        # the covariate is zeros only
    return x


def finite_states(opt):
    """The indexes of the parameters whose exp_avg or exp_avg_sq is not finite."""
    return [i for i, (p, s) in enumerate(opt.state.items())
            if not all(bool(s[k].isfinite().all()) for k in ("exp_avg", "exp_avg_sq"))]


def main(code, steps, flags):
    sys.path.insert(0, code)
    import data
    import model as M
    import train
    if "--compile" not in flags:
        flags = flags + ["--compile", "false"]
    args = train.parse_args(flags)
    if args.missing != "timestral":
        raise SystemExit(f"the run has missing={args.missing}, not timestral")
    torch.manual_seed(args.seed)
    device, gen = torch.device("cuda"), torch.Generator().manual_seed(0)
    model, opt = train.build(args, device)
    query = model.transformer.forecast_query
    print(f"FLAGS: {' '.join(flags)}")
    print(f"the cases of the rows: {CASES}")
    print(f"window {args.window}, patch {args.patch}, missing {model.missing}, {sum(p.numel() for p in model.parameters()):,} "
          f"parameters (with the teacher)")
    roles = torch.tensor([data.ROLE_TARGET, data.ROLE_PAST_COV] * 4)
    series = M.Series(torch.arange(4).repeat_interleave(2), roles, device)
    ids = torch.zeros(8, dtype=torch.long, device=device)
    grad_max, sq_max, first_bad, loss_bad = 0.0, 0.0, None, None
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = train.lr_at(step, args) * group.get("lr_mult", 1.0)
        model.train()
        opt.zero_grad()
        x = rows(gen, args.window, args.patch, CASES).to(device)
        loss = train.latent_objective(model, x, ids, ids, None, None, args, series)[0]
        if loss_bad is None and not bool(torch.isfinite(loss)):
            loss_bad = step
        loss.backward()
        grad_max = max(grad_max, float(query.grad.abs().max()))
        opt.step()
        model.update_teacher(train.ema_tau_at(step, args))
        sq_max = max(sq_max, float(opt.state[query]["exp_avg_sq"].max()))
        if first_bad is None and finite_states(opt):
            first_bad = step
    bad = finite_states(opt)
    other = max(float(s["exp_avg_sq"].max()) for p, s in opt.state.items() if p is not query)
    print(f"{steps} steps: largest gradient of forecast_query {grad_max:.3e}, largest exp_avg_sq of forecast_query "
          f"{sq_max:.3e} (over the steps)")
    print(f"AdamW states not finite at the last step: {bad or 'none'} of {len(opt.state)}; the first step with a state "
          f"that is not finite: {first_bad or 'none'}; the first step with a loss that is not finite: {loss_bad or 'none'}")
    print(f"at the last step: exp_avg_sq of forecast_query {float(opt.state[query]['exp_avg_sq'].max()):.3e}, the other "
          f"states {other:.3e}; the L2 norm of forecast_query {float(query.detach().norm()):.3e}")
    print(f"peak GPU memory of the tensors: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main(sys.argv[1], int(sys.argv[2]), sys.argv[cut + 1:])
