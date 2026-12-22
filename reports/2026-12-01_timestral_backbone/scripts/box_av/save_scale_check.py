"""cf#513, 2026-12-22 (run_box_av_f_brief.md, cf-513av): the check of the brief before the first head of [F] (and [F+Lrep]):
"Check that a loaded [F] save has the attention scale sqrt(32) / 64 before the first head."

The save of 3f3945b4 holds no muP argument, but each layer holds its muP scales as buffers (attn_logit_scale, and
residual_branch_scale when the layer count differs from the base). M.load_backbone of the head code (train_head.py and score.py
load the backbone with it) reads these buffers and gives them to set_scales. The script loads the save on the CPU with
M.load_backbone of the code folder, and checks each layer (student encoder, forecaster, EMA teacher encoder):
  - the attribute attn_scale (the scale that the forward pass gives to the attention) = sqrt(32) / 64.
  - the buffer attn_logit_scale of the save = sqrt(32) / 64.
  - branch_scale None (6 layers in each stack = the muP base of 6 layers: no branch scale).
The buffers are float32: the loaded scale is sqrt(32) / 64 rounded to float32 (0.0883883461), and the trainer gives the float64
value (0.0883883476). The attention kernel and scaled_dot_product_attention compute in float32, so the test compares the 2 values at
float32 precision (equal float32 values).
The last line is "save_scale_check: PASS" or "save_scale_check: FAIL: <the failed tests>".
    CUDA_VISIBLE_DEVICES= python3 save_scale_check.py <code folder> <backbone save .pth>
"""
import math
import os
import sys

import torch

code, path = sys.argv[1], os.path.abspath(sys.argv[2])
sys.path.insert(0, code)
os.chdir(code)
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402

state = torch.load(path, map_location="cpu", weights_only=False)
config = M.config_of({k: v for k, v in state.items() if not k.startswith("channel_mixing_module.")})
width, heads = config["width"], config["heads"]
WANT = math.sqrt(256 // heads) / (width // heads)
F32 = lambda v: float(torch.tensor(float(v), dtype=torch.float32))   # noqa: E731 - the value at float32 precision
fails = []


def check(label, ok, detail):
    print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        fails.append(label)


print(f"save {path}; code {code}; config of the save: width {width}, heads {heads} (head size {width // heads}), encoder "
      f"layers {config.get('encoder_layers')}, forecaster layers {config.get('forecaster_layers')}, arch {config.get('arch')}, "
      f"sphere {config.get('sphere')}; the scale of the test: sqrt({256 // heads}) / {width // heads} = {WANT:.10f} (float32: "
      f"{F32(WANT):.10f})")
check("the shape of the save", (width, heads) == (512, 8), f"width {width}, heads {heads}")
model = M.load_backbone(path, "cpu", "fp32")
layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (M.Layer, TB.TimestralLayer))]
rows = []
for name, layer in layers:
    buf = state.get(f"{name}.attn_logit_scale")
    rows.append((name, layer.attn_scale, None if buf is None else float(buf), layer.branch_scale))
print(f"{len(layers)} layers: " + "; ".join(f"{n}: attn_scale {s}, buffer {b}, branch_scale {br}" for n, s, b, br in rows))
ok_attr = [n for n, s, _, _ in rows if s is not None and F32(s) == F32(WANT)]
ok_buf = [n for n, _, b, _ in rows if b is not None and F32(b) == F32(WANT)]
check("the attribute attn_scale of each loaded layer = sqrt(32) / 64", len(layers) > 0 and len(ok_attr) == len(layers),
      f"{len(ok_attr)} of {len(layers)} layers")
check("the buffer attn_logit_scale of each layer in the save = sqrt(32) / 64", len(layers) > 0 and len(ok_buf) == len(layers),
      f"{len(ok_buf)} of {len(layers)} layers")
check("no residual branch scale (6 layers in each stack = the muP base)", all(br is None for _, _, _, br in rows),
      f"{sum(br is not None for _, _, _, br in rows)} layers with a branch scale")
enc = sum(n.startswith("transformer.encoder_layers.") for n, _ in layers)
fc = sum(n.startswith("transformer.layers.") for n, _ in layers)
te = sum(n.startswith("teacher_encoder_layers.") for n, _ in layers)
check("the layers: 6 encoder, 6 forecaster, 6 teacher encoder", (enc, fc, te) == (6, 6, 6), f"{enc}, {fc}, {te}")
print(f"save_scale_check: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
