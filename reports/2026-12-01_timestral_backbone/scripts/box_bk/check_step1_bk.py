"""cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, checks 1 and 3 before the start): the step-1 model of [L9-Fixed] on the GPU, and the
muP record of a step-1 save. sqrt(6/9) = 0.8165 is the Depth-muP factor of 9 layers on the base of 6 (code 756450d0).
  model: the model and the AdamW of the FLAGS (train.parse_args, train.build on cuda). Each layer of both stacks (the encoder and the
         forecaster) and of the teacher has the branch scale sqrt(6/9) and no attention scale (width 256 = the base width). Each weight
         matrix (2-D) of a residual branch of both stacks has the rate multiplier sqrt(6/9) (lr 1e-3 x sqrt(6/9)). Each other trained
         parameter has the multiplier 1. The muP record of the state dict has the rule "mup" and the base of the FLAGS.
  save:  a step-1 save of the trainer (<run>_0k.pth with --save-at 1, and its _optimizer.pth): its muP record has the rule "mup". Its
         optimizer file has the step 1 and the same rate multipliers (load_state_dict into the AdamW of the FLAGS). M.load_backbone
         (the loader of train_head.py and score.py) gives the branch scale sqrt(6/9) to each layer.
Exit code 0 and the last line PASS: the check passes.
    python3 check_step1_bk.py model <code folder> -- <FLAGS>
    python3 check_step1_bk.py save <code folder> <save .pth> -- <FLAGS>
"""
import math
import sys

import torch

D = math.sqrt(6 / 9)
WANT = {"base_width": 256, "base_layers": 6, "init_input": 1.0, "init_output": 1.0, "rule": "mup"}


def close(a, b, tol=1e-12):
    return a is not None and abs(float(a) - b) < tol


def main(mode, code, rest):
    sys.path.insert(0, code)
    import model as M
    import timestral_blocks as TB
    import train
    cut = rest.index("--")
    flags, extra = rest[cut + 1:], rest[:cut]
    fails = []
    device = torch.device("cuda" if mode == "model" else "cpu")
    args = train.parse_args(flags + ([] if mode == "model" else ["--compile", "false"]))
    torch.manual_seed(args.seed)
    model, opt = train.build(args, device)
    stacks = M.mup_stacks(model)
    branch = [n for n, p in model.named_parameters() if n.startswith(tuple(stacks)) and p.dim() == 2]
    trained = [n for n, _ in model.named_parameters() if not n.startswith("teacher_")]
    if mode == "model":
        print(f"the model of the FLAGS on {torch.cuda.get_device_name(0)}: rule {args.mup_rule}, "
              f"{sum(p.numel() for n, p in model.named_parameters() if not n.startswith('teacher_')):,} trained parameters")
        for prefix, layers in stacks.items():
            bs = [layer.branch_scale for layer in layers]
            ok = len(layers) == 9 and all(close(b, D) for b in bs) and all(layer.attn_scale is None for layer in layers)
            fails += [] if ok else [f"stack {prefix}"]
            print(f"  stack {prefix}: {len(layers)} layers, branch scales {sorted(set(bs))}, attention scales "
                  f"{sorted({str(layer.attn_scale) for layer in layers})}: {'PASS' if ok else 'FAIL'}")
        every = [(n, m) for n, m in model.named_modules() if isinstance(m, (M.Layer, TB.TimestralLayer))]
        ok = all(close(m.branch_scale, D) for _, m in every)
        fails += [] if ok else ["all layers"]
        print(f"  all {len(every)} layers of the model (the teacher included): branch scale {D:.10f}: {'PASS' if ok else 'FAIL'}")
        group = {n: g for g in opt.param_groups for n, p in model.named_parameters() if any(p is q for q in g["params"])}
        bad_b = [n for n in branch if not (close(group[n].get("lr_mult"), D) and close(group[n]["lr"], 1e-3 * D, 1e-15))]
        bad_o = [n for n in trained if n not in branch and not close(group[n].get("lr_mult", 1.0), 1.0)]
        fails += ["branch rates"] * bool(bad_b) + ["other rates"] * bool(bad_o)
        print(f"  AdamW: {len(branch)} branch matrices with lr_mult {D:.10f} and lr {1e-3 * D:.6g}: "
              f"{'PASS' if not bad_b else 'FAIL ' + str(bad_b[:5])}; {len(trained) - len(branch)} other trained parameters with "
              f"lr_mult 1: {'PASS' if not bad_o else 'FAIL ' + str(bad_o[:5])}; weight decays "
              f"{sorted({g['weight_decay'] for g in opt.param_groups})}, eps {sorted({g['eps'] for g in opt.param_groups})}")
        record = M.mup_of(model.state_dict())
        ok = record == WANT
        fails += [] if ok else ["record"]
        print(f"  the muP record of the model: {record}: {'PASS' if ok else 'FAIL'}")
    else:
        save = extra[0]
        state = torch.load(save, map_location="cpu", weights_only=False)
        record = M.mup_of(state)
        ok = record == WANT
        fails += [] if ok else ["record"]
        print(f"the step-1 save {save}: the muP record {record}: {'PASS' if ok else 'FAIL'}")
        o = torch.load(save[:-4] + "_optimizer.pth", map_location="cpu", weights_only=False)
        groups = o["optimizer_state_dict"]["param_groups"]
        index = {i: g for g in groups for i in g["params"]}
        # optimizer.state_dict() numbers the parameters group by group. load_state_dict gives each group of the AdamW of the FLAGS the
        # saved values (lr_mult among them) and keeps its parameters: then each parameter gets its saved multiplier by identity.
        opt.load_state_dict(o["optimizer_state_dict"])
        name_of = {id(p): n for n, p in model.named_parameters()}
        saved = {name_of[id(p)]: g.get("lr_mult", 1.0) for g in opt.param_groups for p in g["params"]}
        bad_b = [n for n in branch if not close(saved.get(n), D)]
        bad_o = [n for n in trained if n not in branch and not close(saved.get(n), 1.0)]
        ok = o["step"] == 1 and len(index) == len(trained) == len(saved) and not bad_b and not bad_o
        fails += [] if ok else ["optimizer file"]
        print(f"  its optimizer file: step {o['step']}, {len(index)} parameters in {len(groups)} groups (lr_mult "
              f"{sorted({round(g.get('lr_mult', 1.0), 10) for g in groups})}, lr at step 1 {sorted({g['lr'] for g in groups})}); "
              f"{len(branch)} branch matrices at lr_mult {D:.10f}, the other {len(trained) - len(branch)} at 1: {'PASS' if ok else 'FAIL'}")
        loaded = M.load_backbone(save)
        every = [m for m in loaded.modules() if isinstance(m, (M.Layer, TB.TimestralLayer))]
        ok = bool(every) and all(close(m.branch_scale, D, 1e-6) for m in every) and all(m.attn_scale is None for m in every)
        fails += [] if ok else ["load_backbone"]
        print(f"  M.load_backbone (the loader of the heads and the scores): {len(every)} layers, branch scales "
              f"{sorted({round(float(m.branch_scale), 10) for m in every})}, attention scales {sorted({str(m.attn_scale) for m in every})}: "
              f"{'PASS' if ok else 'FAIL'}")
    print("FAIL: " + ", ".join(fails) if fails else "PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
