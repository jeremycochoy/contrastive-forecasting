"""cf#513, 2026-12-21 (run_box_at_heads_brief.md): the check before the first head of a run on the head box cf-513at. The brief:
"Before the first head of each run, check that the save loads with the sphere (the buffer latent_sphere) and that the head reads
the commit of its trainer." On the box, with the head code (HEAD_CODE of run.env): model.load_backbone of that code loads the save
(strict, as train_head.py does), then the script reads:
  1. the key transformer.latent_sphere in the state dict of the save.
  2. the buffer transformer.latent_sphere of the loaded backbone, and its value (1 = the sphere is on).
  3. the sphere field of config_of (the arch_config of the save).
WANT=true (a sphere run): all 3 show the sphere. WANT=false ([C] + L_rep): none shows it. The last line is PASS or FAIL.
The commit part of the check (the code of the trainer = the head code) is on elisa (jobs_at.sh: CODE of the run.env of the trainer
against HEAD_CODE, and the md5 of the code files).
    python3 first_head_check.py <head code folder> <save .pth> <true|false>
"""
import json
import sys

code, save, want = sys.argv[1], sys.argv[2], sys.argv[3] == "true"
sys.path.insert(0, code)
import torch  # noqa: E402
import model as M  # noqa: E402

state = torch.load(save, map_location="cpu", weights_only=False)
cfg = M.config_of(state)
sphere_cfg = [(k, v) for k, v in cfg.items() if "sphere" in k.lower()]
in_state = "transformer.latent_sphere" in state
backbone = M.load_backbone(save, "cpu")
buffers = dict(backbone.named_buffers())
buf = buffers.get("transformer.latent_sphere")
params = sum(p.numel() for p in backbone.parameters())
print(f"save {save}")
print(f"head code {code}; the backbone loads (strict): {type(backbone).__name__}, {params:,} parameters")
print(f"config of the save: {json.dumps({k: v for k, v in cfg.items() if not isinstance(v, (list, tuple)) or len(v) < 8})}")
print(f"1. key transformer.latent_sphere in the save: {in_state}")
print(f"2. buffer transformer.latent_sphere of the loaded backbone: {None if buf is None else float(buf)}")
print(f"3. sphere fields of the config: {sphere_cfg}")
on = [in_state, buf is not None and float(buf) == 1.0, any(bool(v) for _, v in sphere_cfg)]
ok = all(on) if want else not any(on)
print(f"{'PASS' if ok else 'FAIL'}: want the sphere {'on' if want else 'off'}; seen 1 2 3 = {' '.join(str(int(x)) for x in on)}")
sys.exit(0 if ok else 1)
