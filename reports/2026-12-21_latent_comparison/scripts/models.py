"""The 5 models of issue #525, each at the end of its training, and the latents of a batch of windows.

- L_align, L_align + L_rep and L_align + L_rep 8+8: the runs of #513 (contrastive-forecasting) at step 80,000, the end
  of their D2Z. Their latents: latents.layer_states, the state of the last context token after each encoder layer, then
  h. L_align and L_align + L_rep: 6 + 6 layers, width 256. L_align + L_rep 8+8: 8 + 8 layers, width 192.
- Timestral, our run: the run moirai_cov8h_d2z_32k_conv3_flip of timestral-reproduction #25 (code 24afa22), step 80,000.
- Timestral-5M, released: mistralai/Timestral-5M, Hugging Face revision bdd20cfc, with no conv.
  The context tokens of a Timestral model read only the context tokens, thus that stream is its encoder. Its latents:
  the state of the context token of the last patch after each of the 8 blocks, then after the out_norm RMSNorm of the
  stack (width 192).

The Timestral code must be on PYTHONPATH: timestral_repro at 24afa22 and the released package timestral (run.sh).
"""
import sys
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


@torch.no_grad()
def timestral_states(model, x, horizon=1):
    """[n, 9, 192] float32: the state of the context token of the last patch of each window after each block, then
    after out_norm. ``x`` [n, T] float32, NaN for a value that is not observed. The released forecaster gives the
    model the observed values, forward filled, and their mask (forecaster.py, _as_context and _assemble_rows). The
    pass is predict_block with ``horizon`` query tokens, which the context tokens do not read."""
    from timestral.forecaster import ffill_with_mask
    observed = torch.isfinite(x)
    inputs = ffill_with_mask(torch.where(observed, x, torch.zeros_like(x)), observed)
    last, states = x.shape[1] // model.config.patch_size - 1, []
    keep = lambda module, args, out: states.append(out[:, last].float())
    hooks = [m.register_forward_hook(keep) for m in [*model.transformer.layers, model.transformer.out_norm]]
    try:
        model.predict_block(inputs, observed, torch.arange(len(x), device=x.device), horizon)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(states, dim=1)


def relative_difference(a, b):
    """The largest |a - b| of each state over the largest |a| of that state, then the largest over the states.
    a, b [n, states, H] or [n, H]."""
    return float(((a - b).abs().amax(dim=(0, -1)) / a.abs().amax(dim=(0, -1)).clamp_min(1e-12)).max())


@torch.no_grad()
def check_timestral(model, x):
    """The largest relative_difference of 2 proofs of timestral_states on the windows x: the states do not change with
    more query tokens, and the last state is out_norm of the state after the last block. The difference is relative:
    the residual stream of Timestral-5M, released holds values up to about 700, where the float32 rounding alone gives
    absolute differences of about 1e-3 (1e-6 of the values, as our run)."""
    states = timestral_states(model, x)
    return max(relative_difference(states, timestral_states(model, x, horizon=3)),
               relative_difference(states[:, -1], model.transformer.out_norm(states[:, -2])))


def load_models(device, rep_step="80k"):
    """{name: (model, states)} in the order of MODELS: each model, and its function (model, windows [n, T], freq) ->
    states [n, layers, H]."""
    cf_states = lambda backbone, x, freq: latents.layer_states(backbone, x[:, :, None], freq)
    loaded = {name: (load_cf(cf_save(name, rep_step), device), cf_states) for name in CF_RUNS}
    loaded.update({name: (load_timestral(folder, device), lambda model, x, freq: timestral_states(model, x))
                   for name, folder in TIMESTRAL_RUNS.items()})
    return {name: loaded[name] for name in MODELS}
