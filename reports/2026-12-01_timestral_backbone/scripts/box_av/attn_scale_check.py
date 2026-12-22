"""cf#513, 2026-12-22 (run_box_av_f_brief.md, cf-513av): check 3 of the brief on the GPU, before the start of [F] and [F+Lrep].
The brief: "On the GPU, one forward pass on a real batch at width 512: the attention scale of each layer is sqrt(32) / 64."

The script builds the model and the stream as train.main does (the same seeds, the same order: the stream, then train.build, which
runs M.mup_setup before make_teacher), takes the first batch of the run, and runs one forward pass of the training objective
(train.latent_objective, training mode, no backward). Recorders:
  - a forward pre-hook on each layer (student encoder, forecaster, EMA teacher encoder) names the layer of each attention call.
  - kernels.attention (the time attention with the Intervals of the mask) and F.scaled_dot_product_attention (the variate
    attention, and the time attention with a dense mask) record the scale that each call gets. A scale None is the default of
    the kernel: 1 / sqrt(head size) = 1 / 8 at the head size 64.
The model of the recorded pass has no torch.compile (a recorder cannot run in a compiled graph). The compiled model of the run reads
the same float attribute attn_scale of each layer (M.mup_setup sets it before compile_layers): the script also prints the attribute
and the buffer attn_logit_scale of each layer of a model with the FLAGS of the run (torch.compile as in the run).
The buffer attn_logit_scale is float32: part 1 compares it at float32 precision. The test of part 2: each layer has at least one
attention call, and each call has the scale sqrt(32) / 64 (the float64 value of M.mup_setup, within 1e-12) (the head size of the muP base:
--mup-base-width 256 / 8 heads = 32). --expect-fail: a control with no muP flags: the test must fail (the scale 1 / 8).
The last line is "attn_scale_check: PASS" or "attn_scale_check: FAIL: <the failed tests>".
--hub: the Hub stream in place of --data-root (the same rows: check_local_copy.py --sha256), before the end of the local copy.
    CUDA_VISIBLE_DEVICES=<GPU> python3 attn_scale_check.py <code folder> [--expect-fail] [--hub] -- <the FLAGS of run.env>
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

argv = sys.argv[1:]
cut = argv.index("--")
p = argparse.ArgumentParser()
p.add_argument("code")
p.add_argument("--expect-fail", action="store_true")
p.add_argument("--hub", action="store_true")
a = p.parse_args(argv[:cut])
flags = argv[cut + 1:]
sys.path.insert(0, a.code)
os.chdir(a.code)
import data  # noqa: E402
import kernels  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402

t0 = time.time()
args = train.parse_args(flags)
WANT = math.sqrt(256 // args.heads) / (args.width // args.heads)   # sqrt(32) / 64 for --mup-base-width 256, width 512, 8 heads
NO_MUP = (args.width // args.heads) ** -0.5
F32 = lambda v: float(torch.tensor(float(v), dtype=torch.float32))   # noqa: E731 - the kernels compute in float32
args_e = train.parse_args(flags + ["--compile", "false"]) if "--compile" not in flags else args
if a.hub:
    args.data_root = args_e.data_root = None
L.KERNELS = args.kernels
device = torch.device("cuda")
fails = []


def check(label, ok, detail):
    print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        fails.append(label)


def seeded_stream_and_model(ar):
    torch.manual_seed(ar.seed)
    torch.cuda.manual_seed_all(ar.seed)
    np.random.seed(ar.seed)
    shares = dict(mix=ar.mix, arma_ratio=ar.arma_ratio, composite_ratio=ar.composite_ratio,
                  crossfade_ratio=ar.crossfade_ratio, triplets=ar.triplets)
    rows = data.step_rows(ar.batch_size, **shares)
    batches = data.batches(ar.batch_size, **shares, seed=ar.seed, position=train.seed_position(rows, [0, 0]),
                           index=ar.data_index, root=ar.data_root, channels=ar.channels, window=ar.window,
                           covariates=ar.covariates, missing=ar.missing)
    model, _ = train.build(ar, device)
    return rows, batches, model


def layers_of(model):
    out = [(f"transformer.encoder_layers.{i}", m) for i, m in enumerate(model.transformer.encoder_layers)]
    out += [(f"transformer.layers.{i}", m) for i, m in enumerate(model.transformer.layers)]
    if hasattr(model, "teacher_encoder_layers"):
        out += [(f"teacher_encoder_layers.{i}", m) for i, m in enumerate(model.teacher_encoder_layers)]
    return out


print(f"code {a.code}; torch {torch.__version__}; GPU {torch.cuda.get_device_name(0)}; width {args.width}, heads {args.heads} "
      f"(head size {args.width // args.heads}); mup {args.mup}, base width {args.mup_base_width}, base layers "
      f"{args.mup_base_layers}, init input {args.mup_init_input}, init output {args.mup_init_output}; encoder layers "
      f"{args.encoder_layers}, forecaster layers {args.forecaster_layers}; data_root {args.data_root}")
print(f"the scale of the test: sqrt({256 // args.heads}) / {args.width // args.heads} = {WANT:.10f}; with no muP: 1 / "
      f"sqrt({args.width // args.heads}) = {NO_MUP:.10f}")

# Part 1: the model of the run (torch.compile as in the run): the attribute and the buffer of each layer.
_, _, model_c = seeded_stream_and_model(args)
sd = model_c.state_dict()
attrs = []
for name, layer in layers_of(model_c):
    buf = sd.get(f"{name}.attn_logit_scale")
    attrs.append((name, layer.attn_scale, None if buf is None else float(buf), layer.branch_scale))
print(f"part 1 (the model of the run, compile {args.compile}, fused attention {getattr(model_c, 'fused', None)}): "
      f"{len(attrs)} layers; " + "; ".join(f"{n}: attn_scale {s}, buffer {b}, branch_scale {br}" for n, s, b, br in attrs))
ok1 = all(s is not None and F32(s) == F32(WANT) and b is not None and F32(b) == F32(WANT) for _, s, b, _ in attrs)
check("part 1: the attribute attn_scale and the buffer attn_logit_scale of each layer = sqrt(32) / 64", ok1,
      f"{sum(1 for _, s, b, _ in attrs if s is not None and F32(s) == F32(WANT) and b is not None and F32(b) == F32(WANT))} "
      f"of {len(attrs)} layers")
del model_c, sd
torch.cuda.empty_cache()

# Part 2: one forward pass on the first batch, with no torch.compile, and the recorders.
rows, batches, model = seeded_stream_and_model(args_e)
print(f"part 2: the model of the pass: compile {args_e.compile}, fused attention {getattr(model, 'fused', None)}")
current = {"layer": None}
calls = []
for name, layer in layers_of(model):
    layer.register_forward_pre_hook(lambda m, inp, name=name: current.__setitem__("layer", name))
k_attention, sdpa = kernels.attention, torch.nn.functional.scaled_dot_product_attention


def rec_kernel(q, k, v, *rest, **kw):
    scale = rest[5] if len(rest) > 5 else kw.get("scale")
    calls.append((current["layer"], "kernels.attention", scale, tuple(q.shape)))
    return k_attention(q, k, v, *rest, **kw)


def rec_sdpa(q, k, v, *rest, **kw):
    scale = kw.get("scale")
    calls.append((current["layer"], "scaled_dot_product_attention", scale, tuple(q.shape)))
    return sdpa(q, k, v, *rest, **kw)


TB.kernels.attention = rec_kernel
TB.F.scaled_dot_product_attention = rec_sdpa
batch = next(batches)
x, freq_ids, seas_ids = (M.to_device(t, device) for t in batch[:3])
series = M.Series(*batch[3:], device) if args.covariates else None
if series is not None:
    c = data.role_counts(batch[3][:rows["real"]], batch[4][:rows["real"]])
    print(f"first batch: {c['target']} target rows, {c['past_covariate']} past covariate rows, {c['padding']} padding rows "
          f"of the {rows['real']} GiftEvalPretrain rows")
x = train.sign_flip(x)
x, freq_embs, seas_embs, mix = train.mixup(x, freq_ids, seas_ids, model, args_e.mixup_p)
model.train()
with torch.no_grad():
    loss, terms, pad = train.latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args_e, series)
TB.kernels.attention, TB.F.scaled_dot_product_attention = k_attention, sdpa
loss_val = float(loss)
print(f"part 2: x {tuple(x.shape)}, mixup {'yes' if mix is not None else 'no'}; loss {loss_val:.6f}; {len(calls)} attention calls")
by_layer = {}
for layer, kind, scale, shape in calls:
    by_layer.setdefault(layer, []).append((kind, scale, shape))
for name, _ in layers_of(model):
    got = by_layer.get(name, [])
    kinds = sorted({k for k, _, _ in got})
    scales = sorted({"None (the kernel default 1/sqrt(head size))" if s is None else f"{s:.10f}" for _, s, _ in got})
    ok = bool(got) and all(s is not None and abs(s - WANT) < 1e-12 for _, s, _ in got)
    check(f"part 2: {name}", ok, f"{len(got)} calls ({', '.join(kinds) or 'none'}), scales {', '.join(scales) or 'none'}")
other = [c for c in calls if c[0] is None]
check("part 2: no attention call outside the layers", not other, f"{len(other)} calls outside the layers")
check("part 2: a finite loss", math.isfinite(loss_val), f"loss {loss_val:.6f}")
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2 ** 20:,.0f} MiB (torch.cuda.max_memory_allocated); "
      f"time {time.time() - t0:.0f} s")
if a.expect_fail:
    print(f"attn_scale_check (control, the test must fail): {'PASS (the test failed: ' + str(len(fails)) + ' failed tests)' if fails else 'FAIL: the test did not fail'}")
    sys.exit(0 if fails else 1)
print(f"attn_scale_check: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
