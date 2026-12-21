"""The latents of a backbone of train.py for a batch of windows (issue #525).

layer_states gives the state of the last context token of each window after each encoder layer, then h, the output of
the encoder (score.encode). The pass is the B4 pass of score.py up to h: the normaliser of the backbone, its patches,
then its encoder. A forward hook on each encoder layer keeps the state of the last token.
"""
import torch

import data
import model as M
import score


@torch.no_grad()
def layer_states(backbone, x, freq):
    """[n, L + 1, H] float32: the state of the last context token of each window after each of the L encoder layers,
    then h. ``x`` [n, T_raw, 1]: the windows, as score.context gives them with the missing rule of the backbone.
    ``freq``: the frequency of the windows, for the label embeddings of a backbone that reads them."""
    states = []
    keep = lambda module, inputs, out: states.append(out[:, -1].float())
    hooks = [layer.register_forward_hook(keep) for layer in backbone.transformer.encoder_layers]
    try:
        h = encoder_latents(backbone, x, freq)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(states + [h[:, -1].float()], dim=1)


def encoder_latents(backbone, x, freq):
    """h [n, T, H]: the latents of the encoder for the windows ``x`` [n, T_raw, 1], as Forecaster.b4 of score.py
    computes them."""
    n, T_raw, _ = x.shape
    norm = backbone.rev_norm
    x_norm = norm(x, T_raw) if isinstance(norm, M.MeanStdNorm) else norm(x)
    pad = M.patch_padding(norm.pad_mask, backbone.W)
    ids = [torch.full((n,), i, dtype=torch.long, device=x.device) for i in data.freq_labels(freq)]
    return score.encode(backbone, backbone.inputs(x_norm, *ids, pad=norm.pad_mask), pad)
