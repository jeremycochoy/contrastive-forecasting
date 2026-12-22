"""The 5 models of issue #525, each at the end of its training, and the latents of a batch of windows.

- L_align, L_align + L_rep and L_align + L_rep 8+8: the runs of #513 (contrastive-forecasting) at step 80,000, the end
  of their D2Z. Their states: latents.layer_states, the state of the last context token after each encoder layer, then
  h, the latent, which the forecaster reads. L_align and L_align + L_rep: 6 + 6 layers, width 256. L_align + L_rep 8+8:
  8 + 8 layers, width 192.
- Timestral, our run: the run moirai_cov8h_d2z_32k_conv3_flip of timestral-reproduction #25 (code 24afa22), step 80,000.
- Timestral-5M, released: mistralai/Timestral-5M, Hugging Face revision bdd20cfc, with no conv.
  The context tokens of a Timestral model read only the context tokens, thus that stream is its encoder. Its states
  (timestral_states, width 192): the state of the context token of the last patch after each of the first 7 blocks,
  then the latent, then after block 8 and after the out_norm RMSNorm of the stack. The head reads only the query
  tokens. The queries of block 8 read keys and values made from the latent: the output of the norm of the time
  attention of block 8, as h is the input of our forecaster. The context outputs of block 8 and out_norm feed no
  forecast (NO_FORECAST). check_timestral proves it on each model.

The Timestral code must be on PYTHONPATH: timestral_repro at 24afa22 and the released package timestral (run.sh).
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import latents  # noqa: E402
import model as M  # noqa: E402

RUN = Path("/home/jupyter/cf_runs/cf-525")   # the saves, the latents and the logs: never in git
MODELS = ("L_align", "L_align + L_rep", "L_align + L_rep 8+8", "Timestral, our run", "Timestral-5M, released")
FILES = {"L_align": "l_align", "L_align + L_rep": "l_align_l_rep", "L_align + L_rep 8+8": "l_align_l_rep_8x8",
         "Timestral, our run": "timestral", "Timestral-5M, released": "timestral_5m_released"}   # the file names
CF_RUNS = {"L_align": "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k",
           "L_align + L_rep": "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k",
           "L_align + L_rep 8+8": "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"}
# The end of the name of each save: a resumed run adds _r2. The step of L_align + L_rep is an argument (60k for a test).
SAVE_ENDS = {"L_align": "_r2_80k", "L_align + L_rep": "_r2_{step}", "L_align + L_rep 8+8": "_80k"}
TIMESTRAL_RUNS = {
    "Timestral, our run": Path("/home/jupyter/rnd_runs/timestral-reproduction-25/box_runs/"
                               "moirai_cov8h_d2z_32k_conv3_flip"),
    "Timestral-5M, released": Path("/home/jupyter/.cache/huggingface/hub/models--mistralai--Timestral-5M/snapshots/"
                                   "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"),
}
WINDOW = 32768   # the training window of the 5 models, in values
TIMESTRAL_FILES = ("config.json", "model.safetensors")   # the files of a Timestral folder that both loaders read
NO_FORECAST = "no forecast path"   # the label of a state that no forecast reads
# The bounds of the proofs of check_timestral. The residual stream of Timestral-5M, released holds values up to about
# 3,000, where the float32 rounding alone gives absolute differences of about 1e-3: thus each difference is relative.
# A state of a wrong token or a wrong state changes by exactly 0 where a proof needs a change.
CHECK_LIMIT, CHANGE_FLOOR = 1e-4, 1e-3
# The proofs of check_timestral: True for a value that must be CHECK_LIMIT or less, False for a value over CHANGE_FLOOR.
PROOFS = {"more query tokens": True, "another forecast_query": True, "another last patch": False,
          "noise after the last block": True, "noise on the latent": False}


def cf_save(name, rep_step="80k"):
    """The path of the save of a cf run (run.sh copies it from S3). ``rep_step``: the step of L_align + L_rep."""
    return RUN / "ckpt" / f"{CF_RUNS[name]}{SAVE_ENDS[name].format(step=rep_step)}.pth"


def save_files(name, rep_step="80k"):
    """The files of the save of a model: the save of a cf run, or the files of a Timestral folder that its loader
    reads."""
    return [cf_save(name, rep_step)] if name in CF_RUNS else [TIMESTRAL_RUNS[name] / f for f in TIMESTRAL_FILES]


def load_cf(path, device):
    """A cf backbone as score.py loads it: fp32, eval mode, the fused attention of a frozen backbone on a GPU."""
    backbone = M.load_backbone(str(path), device, "fp32")
    if backbone.window * backbone.W != WINDOW or backbone.missing != "timestral":
        raise ValueError(f"{path}: a window of {backbone.window * backbone.W} values and the missing rule "
                         f"{backbone.missing!r}, not {WINDOW} and 'timestral'")
    return M.fuse_frozen(backbone, device)


def load_timestral(folder, device):
    """A Timestral model as timestral_repro (ewma.py, load_forecaster) loads it: with the conv that its config.json
    gives (our run), else as the released loader does. float32, eval mode."""
    from timestral import TimestralModel
    from timestral.loading import load_model
    from timestral_repro.conv import ConvConfig, depthwise_conv_of, load_conv_model
    conv = depthwise_conv_of(folder)
    model = load_conv_model(folder, TimestralModel, ConvConfig, device) if conv else load_model(str(folder), device)
    if model.config.context_length != WINDOW or WINDOW % model.config.patch_size:
        raise ValueError(f"{folder}: a context of {model.config.context_length} values, not {WINDOW}")
    return model.eval()


def state_names(name, count):
    """(names, latent): the names of the ``count`` states of a model in the order of the pass (load_models), and the
    name of its latent. A cf run: after each encoder layer, then h. A Timestral model of B blocks (timestral_states):
    after each block but the last, the norm of the time attention of block B, then after block B and after out_norm,
    which feed no forecast."""
    if name in CF_RUNS:
        return [f"layer {i + 1}" for i in range(count - 1)] + ["h"], "h"
    blocks = count - 2
    latent = f"block {blocks} time-attention norm"
    return ([f"block {i + 1}" for i in range(blocks - 1)]
            + [latent, f"block {blocks}, {NO_FORECAST}", f"out_norm, {NO_FORECAST}"]), latent


def time_norm(block):
    """The norm of the time attention of a Timestral block. Its output is the input of the queries, the keys and the
    values of that attention. A block of the kind time_variate holds it first, variate_time second."""
    norms = [norm for norm, attn in zip(block.attn_norms, block.attns) if attn.is_time]
    if len(norms) != 1:
        raise ValueError(f"a block with {len(norms)} time attentions, not 1")
    return norms[0]


def context_tokens(model, x):
    """The count of the context tokens of the windows x [n, T]: one for each patch."""
    return x.shape[1] // model.config.patch_size


def last_context_token(model, x):
    """The index of the context token of the last patch of the windows x."""
    return context_tokens(model, x) - 1


def forecast(model, x, horizon=1):
    """[n, horizon values, quantiles]: the forecast of ``horizon`` patches after the windows x [n, T] float32, NaN for
    a value that is not observed. The released forecaster gives the model the observed values, forward filled, and
    their mask (forecaster.py, _as_context and _assemble_rows), then calls predict_block."""
    from timestral.forecaster import ffill_with_mask
    observed = torch.isfinite(x)
    inputs = ffill_with_mask(torch.where(observed, x, torch.zeros_like(x)), observed)
    return model.predict_block(inputs, observed, torch.arange(len(x), device=x.device), horizon)


@torch.no_grad()
def timestral_states(model, x, horizon=1):
    """[n, blocks + 2, 192] float32: the states of the last context token of each window x [n, T] in the order of the
    pass (state_names). After each block but the last, then the output of time_norm of the last block (our run: the
    output of the norm after the conv, which ConvBlock puts before the norm), then after the last block and after
    out_norm. The hooks keep each state when the pass makes it. The pass is forecast with ``horizon`` query tokens,
    which the context tokens do not read."""
    last, token, states = model.transformer.layers[-1], last_context_token(model, x), []
    keep = lambda module, args, out: states.append(out[:, token].float())
    modules = [*model.transformer.layers[:-1], time_norm(last), last, model.transformer.out_norm]
    hooks = [module.register_forward_hook(keep) for module in modules]
    try:
        forecast(model, x, horizon)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(states, dim=1)


def relative_difference(a, b):
    """The largest |a - b| of each state over the largest |a| of that state, then the largest over the states.
    a, b [n, states, H]."""
    return float(((a - b).abs().amax(dim=(0, -1)) / a.abs().amax(dim=(0, -1)).clamp_min(1e-12)).max())


def smallest_change(a, b):
    """The largest |a - b| of a state of a window over the largest |a| of that state, then the smallest over the
    windows and the states. a, b [n, states, H]."""
    return float(((a - b).abs().amax(dim=-1) / a.abs().amax(dim=-1).clamp_min(1e-12)).min())


@contextmanager
def noise_at_context(module, tokens, seed=0):
    """In the with block, the output of ``module`` [n, S, H] holds noise of the normal law at its first ``tokens``
    tokens: the context tokens."""
    def hook(mod, args, out):
        noise = torch.randn(out[:, :tokens].shape, generator=torch.Generator(out.device).manual_seed(seed),
                            device=out.device, dtype=out.dtype)
        return torch.cat([noise, out[:, tokens:]], dim=1)
    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def normalized_forecast(model, x):
    """[n, 1, values x quantiles]: the forecast of one patch after the windows x before predict_block scales it back.
    Thus a change has the scale of the window: a window with a high level and a small spread changes as much as the
    others."""
    out = []
    hook = model.head.register_forward_hook(lambda module, args, y: out.append(y.flatten(1)[:, None]))
    try:
        forecast(model, x)
    finally:
        hook.remove()
    return out[0]


@torch.no_grad()
def check_timestral(model, x, seed=0):
    """{proof: value} of PROOFS: proofs that timestral_states gives the states of the last context token of the windows
    x, and a latent that the forecast reads.
    - more query tokens, another forecast_query: relative_difference of the states with 3 query tokens, and with another
      forecast_query. A query token reads forecast_query.
    - another last patch: smallest_change of the states with other values in the last patch. A token before the last
      context token does not read it.
    - noise after the last block: relative_difference of the normalized forecast with noise at the context outputs of
      the last block. This proves the label NO_FORECAST of the last 2 states.
    - noise on the latent: smallest_change of the normalized forecast with noise on the latent at the context tokens.
      Noise on a state that no forecast reads does not change the forecast."""
    states, query = timestral_states(model, x), model.representation.forecast_query
    saved, generator = query.clone(), torch.Generator(x.device).manual_seed(seed)
    query.copy_(torch.randn(query.shape, generator=generator, device=x.device))
    try:
        other_query = timestral_states(model, x)
    finally:
        query.copy_(saved)
    changed, patch = x.clone(), model.config.patch_size
    scale = 1 + x.abs().nan_to_num().amax(dim=1, keepdim=True)   # the scale of each window
    changed[:, -patch:] = scale * torch.randn((len(x), patch), generator=generator, device=x.device)
    reference, tokens, last = normalized_forecast(model, x), context_tokens(model, x), model.transformer.layers[-1]
    with noise_at_context(last, tokens, seed):
        no_path = normalized_forecast(model, x)
    with noise_at_context(time_norm(last), tokens, seed):
        on_latent = normalized_forecast(model, x)
    return {"more query tokens": relative_difference(states, timestral_states(model, x, horizon=3)),
            "another forecast_query": relative_difference(states, other_query),
            "another last patch": smallest_change(states, timestral_states(model, changed)),
            "noise after the last block": relative_difference(reference, no_path),
            "noise on the latent": smallest_change(reference, on_latent)}


def failed_proofs(proofs):
    """The names of the proofs of check_timestral whose value is not inside its bound (PROOFS), NaN included."""
    return [name for name, value in proofs.items()
            if not (value <= CHECK_LIMIT if PROOFS[name] else value > CHANGE_FLOOR)]


def load_models(device, rep_step="80k"):
    """{name: (model, states)} in the order of MODELS: each model, and its function (model, windows [n, T], freq) ->
    states [n, states, H], in the order of state_names."""
    cf_states = lambda backbone, x, freq: latents.layer_states(backbone, x[:, :, None], freq)
    loaded = {name: (load_cf(cf_save(name, rep_step), device), cf_states) for name in CF_RUNS}
    loaded.update({name: (load_timestral(folder, device), lambda model, x, freq: timestral_states(model, x))
                   for name, folder in TIMESTRAL_RUNS.items()})
    return {name: loaded[name] for name in MODELS}
