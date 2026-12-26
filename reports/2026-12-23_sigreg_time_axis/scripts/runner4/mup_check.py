"""cf#513 [S64-muP-1.45M] on cf-528e (run_brief_4runs.md, run 3: "Check at step 1: hidden rate x 1/2, output init x 1/sqrt(2),
attention scale sqrt(16)/32 = 0.125, about 1.45M parameters"). It reads the state of the run at its start: the 0k save (the
weights after the init) and its optimizer file (the parameter groups), with the code of the run (4f5f4dc7), on the CPU.
  1. The parameters of the 0k save (no teacher).
  2. The rate multiplier lr_mult of each parameter group of the 0k optimizer file. The names of the parameters of each group come
     from train.build of the same FLAGS on the CPU (the groups of build are in the same order, with the same sizes).
  3. The init factor of each weight: the std of the weight in the 0k save over the std of the same weight in a model of the same
     FLAGS with no muP (--mup false, the same seed), with the muP class of the weight (model.mup_rules: hidden, output, input).
  4. The attention logit scale: the buffers attn_logit_scale of the 0k save (no buffer: 1 / sqrt(head size)).
    python3 mup_check.py <code> <run.env> <0k save> <0k optimizer file>
"""
import collections
import math
import os
import subprocess
import sys

code, env, save, optimizer = sys.argv[1:5]
sys.path.insert(0, code)
os.chdir(code)
import torch  # noqa: E402

import model as M  # noqa: E402
import train  # noqa: E402

flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                       capture_output=True, text=True, check=True).stdout.split()


def plain(fl):  # the FLAGS with no muP: no --mup true and no --mup-<name> <value>
    out, i = [], 0
    while i < len(fl):
        if fl[i] == "--mup" or fl[i].startswith("--mup-"):
            i += 2
            continue
        out.append(fl[i]); i += 1
    return out


def build(fl):
    a = train.parse_args(fl)
    a.compile = False
    torch.manual_seed(a.seed)
    m, opt = train.build(a, torch.device("cpu"))
    return a, m, opt


a, m_mup, opt_mup = build(flags)
_, m_plain, _ = build(plain(flags))
sd = torch.load(save, map_location="cpu", weights_only=False)
st = torch.load(optimizer, map_location="cpu", weights_only=False)
ok = True
student = {k: v for k, v in sd.items() if not k.startswith("teacher_")}
names = [n for n, _ in m_mup.named_parameters() if not n.startswith("teacher_")]
n_params = sum(student[n].numel() for n in names)
print(f"1. the 0k save {os.path.basename(save)} (step {st['step']} in its optimizer file): {n_params:,} parameters (no teacher)")
# 2. the rate multipliers
groups = st["optimizer_state_dict"]["param_groups"]
built = opt_mup.param_groups
name_of = {id(p): n for n, p in m_mup.named_parameters()}
print(f"2. the parameter groups of the 0k optimizer file: {len(groups)} (train.build on the CPU: {len(built)})")
same_shape = len(groups) == len(built) and all(len(g["params"]) == len(b["params"]) for g, b in zip(groups, built))
print(f"   the groups of the file and of build have the same sizes: {same_shape}")
for g, b in zip(groups, built):
    gn = [name_of[id(p)] for p in b["params"]]
    kinds = collections.Counter(n.split(".")[-1] for n in gn)
    print(f"   lr_mult {g.get('lr_mult', 1.0):.4g} (lr {g['lr']:.4g} at step {st['step']}), weight decay {g['weight_decay']:.4g}, "
          f"eps {g['eps']:.3g}: {len(gn)} tensors ({dict(kinds)}), e.g. {gn[:3]}")
# 3. the init factors, by the muP class
rules = None
try:
    arch = dict(width=a.width, heads=a.heads, encoder_layers=a.encoder_layers, forecaster_layers=a.forecaster_layers,
                patch_embedding=a.patch_embedding, dropout=a.dropout, dropkey=a.dropkey, conv=a.conv_kernel,
                dtype=a.precision, sphere=a.latent_sphere == "true", norm=a.norm, arch="timestral",
                labels=a.time_scale_embedding == "learned", query_tokens=a.query_tokens, block_size=a.forecast_block,
                qk_norm=a.qk_norm, attn_out_norm=a.attn_out_norm, block_norm=a.block_norm, ffn=a.ffn, patch=a.patch,
                window=a.window // a.patch, missing=a.missing, late_queries=a.late_queries)
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        base = M.build_backbone(**dict(arch, width=a.mup_base_width))
        delta = M.build_backbone(**dict(arch, width=2 * a.mup_base_width))
        shape = M.build_backbone(**arch)        # the model of the FLAGS with no teacher, as in mup_setup
    rules = M.mup_rules(shape, base, delta)
except Exception as e:  # the classes are for the print only
    print(f"   (no muP classes: {e})")
plain_sd = m_plain.state_dict()
by = collections.defaultdict(list)
for n in names:
    w, p = student[n].float(), plain_sd[n].float()
    if p.numel() < 2 or p.std() == 0:     # a zero init (most biases) gives no factor
        continue
    f = (w.std() / p.std()).item()
    kind = rules[n][0] if rules and n in rules else "?"
    by[(kind, round(f, 3))].append(n)
print("3. the init factor of each parameter with a random init: std in the 0k save / std with no muP (same FLAGS, --mup false, the same seed), by muP class")
for (kind, f), ns in sorted(by.items()):
    print(f"   {kind}: x {f} ({len(ns)} weights), e.g. {ns[:3]}")
# 4. the attention scale
scales = {k: v.item() for k, v in sd.items() if k.endswith("attn_logit_scale") and not k.startswith("teacher_")}
hd = a.width // a.heads
print(f"4. the attention logit scale: {sorted(set(round(v, 6) for v in scales.values()))} in {len(scales)} layers "
      f"(1 / sqrt(head size {hd}) = {1 / math.sqrt(hd):.4f}; sqrt(16) / 32 = {math.sqrt(16) / 32})")
checks = {
    "about 1.45M parameters": abs(n_params - 1.45e6) / 1.45e6 < 0.01,
    "hidden rate x 1/2 (a group of weights with lr_mult 0.5)": any(abs(g.get("lr_mult", 1.0) - 0.5) < 1e-9 for g in groups),
    "output init x 1/sqrt(2) (a weight of the muP class output with the init factor 0.707)":
        any(kind == M.OUTPUT and abs(f - 1 / math.sqrt(2)) < 0.02 for (kind, f) in by),
    "attention scale sqrt(16)/32 = 0.125": len(scales) > 0 and all(abs(v - 0.125) < 1e-6 for v in scales.values()),
}
n_out = sum(len(ns) for (kind, _), ns in by.items() if kind == M.OUTPUT)
for k, v in checks.items():
    extra = f" ({n_out} weights of the class output in the model)" if "output" in k and not v else ""
    print(f"   {'yes' if v else 'NO '}: {k}{extra}")
print("muP check: " + ("PASS" if all(checks.values()) else "NOT ALL: " + "; ".join(k for k, v in checks.items() if not v)))
sys.exit(0 if all(checks.values()) else 1)
