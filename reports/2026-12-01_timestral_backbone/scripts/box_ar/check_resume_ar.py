"""cf#513, 2026-12-21 (the move of [C] + L_rep to cf-513ar, the order of the orchestrator: "Check first that check_resume accepts the
save"). The check of a resume before its start, on the CPU, with the code of the run:
  1. train.check_resume(args, state): the --init-from and the rate flags (schedule, steps, lr, warmup) of the save and of
     the command. It stops the run (SystemExit) when they differ.
  2. the model of the command (train.build on the CPU, --compile false) loads the weights of the save (strict), and its
     AdamW loads the optimizer state of the save.
  3. the step, the rows of the save and the new stream position (train.seed_position: the real windows that the run read
     before). The chunk order of a resumed run starts at this position.
Exit code 0: PASS.
    python3 check_resume_ar.py <code folder> <save .pth> -- <the FLAGS of the run>
"""
import sys

import torch


def main(code, save, flags):
    sys.path.insert(0, code)
    import data
    import train
    flags = flags + ["--resume", save] + ([] if "--compile" in flags else ["--compile", "false"])
    args = train.parse_args(flags)
    state = torch.load(save[:-4] + "_optimizer.pth", map_location="cpu", weights_only=False)
    print(f"save {save}: step {state['step']}, real rows {state['hf_rows_consumed']}, synthetic rows "
          f"{state['synth_rows_consumed']}, init_from {state.get('init_from')}")
    for k in train.RATE_FLAGS:
        print(f"  {k}: the save {state.get(k, '(no record)')}, the command {getattr(args, k)}")
    train.check_resume(args, state)
    print("check_resume: the save is accepted")
    model, opt = train.build(args, torch.device("cpu"))
    model.load_state_dict(torch.load(save, map_location="cpu"))
    opt.load_state_dict(state["optimizer_state_dict"])
    n = sum(p.numel() for p in model.parameters())
    print(f"the model of the command loads the weights of the save (strict, {n:,} parameters), and its AdamW loads the "
          f"optimizer state ({len(state['optimizer_state_dict']['state'])} states)")
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    rows = data.step_rows(args.batch_size, **shares)
    position = train.seed_position(rows, [state["hf_rows_consumed"], state["synth_rows_consumed"]])
    print(f"the new stream position (seed_position): {position:,} real windows read before; data root {args.data_root}")
    print("PASS")


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main(sys.argv[1], sys.argv[2], sys.argv[cut + 1:])
