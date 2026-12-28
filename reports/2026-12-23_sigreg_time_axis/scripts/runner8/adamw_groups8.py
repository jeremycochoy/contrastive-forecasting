"""cf#528 λ=1/100 (run_brief_lambda100.md, "The AdamW groups": "at width 64 and 3 layers (the muP base), each group has lr,
weight decay and epsilon multipliers of 1. Print the groups of train.build once and keep the lines"). train.build of the run
tree with the FLAGS of the run (on the CPU, --compile false, seed 0), then each AdamW group: lr, weight_decay, eps, betas,
their multipliers (against args.lr, train.WEIGHT_DECAY and train.EPS), lr_mult (if any), the tensors and the parameters.
Exit code 0: each multiplier is 1.
    python3 adamw_groups8.py <code dir> <run.env>
"""
import os
import subprocess
import sys

code, env = sys.argv[1], sys.argv[2]
flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env], capture_output=True,
                       text=True, check=True).stdout.split()
sys.path.insert(0, code)
os.chdir(code)
import torch  # noqa: E402
import train  # noqa: E402

args = train.parse_args(flags)
args.compile = False
torch.manual_seed(0)
model, opt = train.build(args, torch.device("cpu"))
print(f"code {code}; mup_rule {args.mup_rule}, completep {args.completep}; width {args.width}, encoder_layers "
      f"{args.encoder_layers}, forecaster_layers {args.forecaster_layers}; args.lr {args.lr}, WEIGHT_DECAY "
      f"{train.WEIGHT_DECAY}, EPS {train.EPS}, BETAS {train.BETAS}")
ok = True
for i, g in enumerate(opt.param_groups):
    m = (g["lr"] / args.lr, g["weight_decay"] / train.WEIGHT_DECAY, g["eps"] / train.EPS)
    ok &= all(x == 1.0 for x in m)
    print(f"group {i}: lr {g['lr']}, weight_decay {g['weight_decay']}, eps {g['eps']}, betas {g['betas']}; multipliers "
          f"lr {m[0]}, weight decay {m[1]}, eps {m[2]}; lr_mult {g.get('lr_mult', '(none)')}; {len(g['params'])} tensors, "
          f"{sum(p.numel() for p in g['params']):,} parameters")
print(f"{len(opt.param_groups)} groups, {sum(p.numel() for g in opt.param_groups for p in g['params']):,} parameters: "
      + ("each multiplier is 1" if ok else "A MULTIPLIER IS NOT 1"))
sys.exit(0 if ok else 1)
