"""The GPU check of round 4 of --covariates (#513): 300 steps of the model and the AdamW of the run
timestral_w4096_align_cov_rep1c, with the code of one folder. A step of the real stream needs 53 GiftEvalPretrain
rows or more (the largest draw), thus about 4,900 MiB of GPU memory. Here, a step reads 8 rows of 4,096 values: 4
series of a target and a past covariate (random walks). In each series, the target starts late, the covariate
starts late, the covariate is zeros only, or the 2 rows start at patch 0. A late row starts at a random patch from 1
to 200. The output: the largest gradient of forecast_query in the steps, and the AdamW states at the last step.

    python3 grad_check.py <code folder> [steps]
"""
import sys

import torch


def rows(gen, roles):
    """x [8, 4096, 1]: 4 series of a target and a past covariate, each with a case of its own."""
    x = torch.randn(8, 4096, 1, generator=gen).cumsum(1) + 50.0
    for k in range(4):
        case, start = int(torch.randint(4, (1,), generator=gen)), int(torch.randint(1, 201, (1,), generator=gen))
        if case == 1:
            x[2 * k, :16 * start] = 0.0        # the target starts late
        elif case == 2:
            x[2 * k + 1, :16 * start] = 0.0    # the covariate starts late
        elif case == 3:
            x[2 * k + 1] = 0.0                 # the covariate is zeros only
    return x


def main(code, steps=300):
    sys.path.insert(0, code)
    import data
    import model as M
    import train
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--window", "4096", "--steps", "166000",
                             "--covariates", "--rep-weight", "1", "--rep-positive", "constant", "--compile", "false"])
    torch.manual_seed(args.seed)
    device, gen = torch.device("cuda"), torch.Generator().manual_seed(0)
    model, opt = train.build(args, device)
    query, largest = model.transformer.forecast_query, 0.0
    roles = torch.tensor([data.ROLE_TARGET, data.ROLE_PAST_COV] * 4)
    series = M.Series(torch.arange(4).repeat_interleave(2), roles, device)
    ids = torch.zeros(8, dtype=torch.long, device=device)
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = train.lr_at(step, args) * group.get("lr_mult", 1.0)
        model.train()
        opt.zero_grad()
        x = rows(gen, roles).to(device)
        train.latent_objective(model, x, ids, ids, None, None, args, series)[0].backward()
        largest = max(largest, float(query.grad.abs().max()))
        opt.step()
        model.update_teacher(train.ema_tau_at(step, args))
    report(opt, query, largest, steps)


def report(opt, query, largest, steps):
    bad = [i for i, (p, s) in enumerate(opt.state.items()) if not all(bool(s[k].isfinite().all())
                                                                       for k in ("exp_avg", "exp_avg_sq"))]
    other = max(float(s["exp_avg_sq"].max()) for p, s in opt.state.items() if p is not query)
    print(f"{steps} steps: largest gradient of forecast_query {largest:.3e}")
    print(f"AdamW states not finite: {bad or 'none'} of {len(opt.state)}")
    print(f"largest exp_avg_sq: forecast_query {float(opt.state[query]['exp_avg_sq'].max()):.3e}, "
          f"the other states {other:.3e}")
    print(f"peak GPU memory of the tensors: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:3]))
