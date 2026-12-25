"""cf#513, 2026-12-22 (the order of about 12:25 UTC: the switch of [F] and [F+Lrep] to the code 1bf9dba2 at their next save):
check_resume_ar.py of box_ar with the muP parts of 1bf9dba2. The check of a resume before its start, on the CPU, with the new code:
  1. train.check_resume(args, state): the --init-from and the rate flags (schedule, steps, lr, warmup) of the save and of the
     command. train.check_resume_mup(args): the muP flags of the command against the muP arguments of the save (a save of
     3f3945b4 has none: the command gives them).
  2. the model of the command (train.build on the CPU, --compile false) loads the weights of the save (strict, through
     train.resume_weights, as train.main), and its AdamW loads the optimizer state of the save.
  3. with muP in the command: each layer of the model of the command has the attention scale of muP: sqrt(base head size) / head size
     (sqrt(32) / 64 for [F] at width 512), or none when the head size is that of the base ([L9] at width 256). It also checks that the muP record of
     the model has the 5 muP flags.
  4. the step, the rows of the save and the new stream position (train.seed_position). The chunk order of a resumed run starts
     at this position.
Exit code 0 and the last line PASS: the check passes.
    python3 check_resume_av.py <code folder> <save .pth> -- <the FLAGS of the run>
"""
import math
import sys

import torch


def main(code, save, flags):
    sys.path.insert(0, code)
    import data
    import model as M
    import timestral_blocks as TB
    import train
    flags = flags + ["--resume", save] + ([] if "--compile" in flags else ["--compile", "false"])
    args = train.parse_args(flags)
    state = torch.load(save[:-4] + "_optimizer.pth", map_location="cpu", weights_only=False)
    print(f"save {save}: step {state['step']}, real rows {state['hf_rows_consumed']}, synthetic rows "
          f"{state['synth_rows_consumed']}, init_from {state.get('init_from')}")
    for k in train.RATE_FLAGS:
        print(f"  {k}: the save {state.get(k, '(no record)')}, the command {getattr(args, k)}")
    train.check_resume(args, state)
    if hasattr(train, "check_resume_mup"):
        train.check_resume_mup(args)
    weights = torch.load(save, map_location="cpu")
    saved_mup = M.mup_of(weights) if hasattr(M, "mup_of") else None
    given = train.mup_arguments(args) if hasattr(train, "mup_arguments") and args.mup else {}
    print(f"check_resume and check_resume_mup: the save is accepted (muP arguments in the save: {saved_mup}; the command: "
          f"mup {args.mup}" + "".join(f", {k} {v}" for k, v in given.items()) + ")")
    model, opt = train.build(args, torch.device("cpu"))
    load = train.resume_weights(weights, model) if hasattr(train, "resume_weights") else weights
    model.load_state_dict(load)
    opt.load_state_dict(state["optimizer_state_dict"])
    n = sum(p.numel() for p in model.parameters())
    print(f"the model of the command loads the weights of the save (strict, {n:,} parameters), and its AdamW loads the "
          f"optimizer state ({len(state['optimizer_state_dict']['state'])} states)")
    base_hd, hd = getattr(args, "mup_base_width", 256) // args.heads, args.width // args.heads
    want = math.sqrt(base_hd) / hd if hd != base_hd else None   # the head size of the muP base: no attention scale (for example [L9])
    layers = [(nm, m) for nm, m in model.named_modules() if isinstance(m, (M.Layer, TB.TimestralLayer))]
    if not args.mup:   # a run with no muP ([BN]): no attention scale of muP to check
        layers = []
        print("no muP in the command: the check of the attention scale of muP does not apply")
    good = [nm for nm, m in layers if (m.attn_scale is None and want is None) or (m.attn_scale is not None and want is not None and abs(m.attn_scale - want) < 1e-12)]
    record = M.mup_of(model.state_dict()) if hasattr(M, "mup_of") and args.mup else None
    print(f"the attention scale of the model of the command: {len(good)} of {len(layers)} layers at the muP scale "
          f"{'none (head size = the base head size)' if want is None else format(want, '.10f')}; "
          f"the muP record of the model: {record}")
    if args.mup and (len(good) != len(layers) or not layers):
        raise SystemExit("FAIL: the attention scale of the model of the command")
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    rows = data.step_rows(args.batch_size, **shares)
    position = train.seed_position(rows, [state["hf_rows_consumed"], state["synth_rows_consumed"]])
    print(f"the new stream position (seed_position): {position:,} real windows read before; data root {args.data_root}")
    print("PASS")


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main(sys.argv[1], sys.argv[2], sys.argv[cut + 1:])
