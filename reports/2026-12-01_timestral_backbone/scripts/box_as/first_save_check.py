"""The check of the first save of a run of cf-513am (cf#513, item 4 of the order of the orchestrator of about 19:43 UTC on
2026-12-16): each AdamW state of the save is finite, and forecast_query moves (its L2 norm grows from 0, its value at
init). The model and its AdamW come from the FLAGS of the run (on the CPU, --compile false), so the order of the
parameters of the optimizer file gives the state of forecast_query. Exit code 0: PASS, 1: FAIL.

    python3 first_save_check.py <code folder> <save .pth> <its _optimizer.pth> -- <the FLAGS of the run>
"""
import sys

import torch


def main(code, save, optimizer, flags):
    sys.path.insert(0, code)
    import train
    if "--compile" not in flags:
        flags = flags + ["--compile", "false"]
    args = train.parse_args(flags)
    model, opt = train.build(args, torch.device("cpu"))
    state = torch.load(optimizer, map_location="cpu", weights_only=False)
    opt.load_state_dict(state["optimizer_state_dict"])
    weights = torch.load(save, map_location="cpu", weights_only=False)
    weights = weights.get("model_state_dict", weights.get("state_dict", weights)) if isinstance(weights, dict) else weights
    names = [k for k in weights if k.endswith("forecast_query") and not k.startswith("teacher")]
    query = model.transformer.forecast_query
    bad = [i for i, (p, s) in enumerate(opt.state.items())
           if not all(bool(s[k].isfinite().all()) for k in ("exp_avg", "exp_avg_sq") if k in s)]
    norm = float(weights[names[0]].float().norm()) if names else float("nan")
    q = opt.state.get(query, {})
    sq = float(q["exp_avg_sq"].max()) if "exp_avg_sq" in q else float("nan")
    print(f"save of step {state['step']}: AdamW states not finite: {bad or 'none'} of {len(opt.state)}")
    print(f"forecast_query ({names[0] if names else 'no key'}): L2 norm {norm:.3e} (0 at init), its largest exp_avg_sq "
          f"{sq:.3e}")
    ok = not bad and norm > 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[cut + 1:])
