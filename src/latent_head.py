"""The training of a head of one latent on frozen forecaster latents (#486).

A head of one latent (the residual block, the linear head) gives the
quantiles of one patch from one forecaster latent. It reads no other
position. So the frozen backbone makes the latents of a batch once, and each
head of that backbone takes its step on them
(``train_forecasting_heads_shared.py``).

A batch gives one :class:`LatentGroup` for each patch size, and one group for
a backbone with one patch size:

* Copy 0 is f^(0), the output of the forecaster. Position t decodes patch
  t + 1, as the forecast branch of the head trainer.
* Copy j is f^(j), the forecaster applied j more times to its own output,
  with the feedback of the eval rollout. Position t decodes patch t + 1 + j.

No latent holds a gradient, and a padded target is in no term.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch

from .blocks import DecoderOnlyTransformerLayer
from .encoders import GRUEncoder
from .forecasting_head import (ForecastingHeadBank, bank_training_inputs,
                               compute_valid_targets,
                               extract_forecaster_latents,
                               masked_quantile_loss, patch_size_groups,
                               quantile_loss, rollout_forecaster_latents,
                               window_latent_norm)
from .norm import patch_padding


@dataclass
class LatentGroup:
    """The frozen latents of the rows of one patch size, with the values that
    a head decodes from them."""

    size: int                      # the patch size P
    share: float                   # the share of the rows of the batch
    copies: list                   # f^(0) .. f^(K), each (n, T, H)
    targets: torch.Tensor          # (n, T_valid, L): patch t + 1 at t
    keep: torch.Tensor | None      # the targets that count, None for all
    encoder: torch.Tensor          # (n, T, H): the encoder latents
    pad: torch.Tensor | None       # (n, T): the patches with no data

    @torch.no_grad()
    def roll(self, backbone, depth):
        """Add the rolled copies f^(1) .. f^(depth). Each copy goes back in at
        the mean norm of the encoder latents of its window over the patches
        that hold data: the normalised feedback, the default of the eval."""
        if depth < len(self.copies):
            return
        pad = None if self.pad is None else self.pad.unsqueeze(2)
        scale = window_latent_norm(self.encoder.unsqueeze(2), pad)
        rolled = rollout_forecaster_latents(
            backbone, self.copies[0].unsqueeze(2), depth, scale=scale)
        self.copies = self.copies[:1] + [f.squeeze(2) for f in rolled]


def set_pass_dtype(backbone, dtype):
    """Run the GRU patch encoder, the attention, the FFN and the convolution
    of a frozen backbone in ``dtype``. The residual stream and the latents
    stay in fp32."""
    for module in backbone.modules():
        if isinstance(module, GRUEncoder):
            module.patch_emb_dtype = dtype
        elif isinstance(module, DecoderOnlyTransformerLayer):
            module.attn_dtype = module.ffn_dtype = module.conv_dtype = dtype


def normalised_latents(backbone, x_norm, pass_rows, patch_size=None, **labels):
    """``(f, e)``, the forecaster and the encoder latents of a normalised
    batch, from passes of at most ``pass_rows`` rows. The GRU patch encoder
    takes the memory of a pass: 4.8 GiB for 256 rows of 1,024 values. The
    patch statistics read the whole batch, so a backbone with them runs it
    in one pass."""
    n = len(x_norm)
    if backbone.patch_stats_kind != "none":
        pass_rows = n
    parts = [extract_forecaster_latents(
        backbone, x_norm[i:i + pass_rows], patch_size=patch_size,
        normalised=True, with_encoder=True,
        **{k: take(v, slice(i, i + pass_rows)) for k, v in labels.items()})
        for i in range(0, n, pass_rows)]
    return (torch.cat([f for f, _, _ in parts]),
            torch.cat([e for _, _, e in parts]))


def take(tensor, rows):
    """``tensor[rows]``, or None for an input that the batch does not carry."""
    return None if tensor is None else tensor[rows]


def value_targets(x, size, forecast_len):
    """The values of the patch after each position, ``(B*C, T_valid, L)``."""
    return compute_valid_targets(x, W=size, forecast_len=forecast_len)[0]


def latent_group(backbone, x_norm, size, forecast_len, pass_rows, keep, pad,
                 share=1.0, **labels):
    """The :class:`LatentGroup` of a normalised batch. ``keep`` and ``pad``
    ``(B, T_raw, C)`` mark the values that a term may score and the left
    padding. None: every value, and no padding."""
    f_bc, e_bc = normalised_latents(backbone, x_norm, pass_rows, size, **labels)
    if keep is not None:
        keep = value_targets(keep.float(), size, forecast_len) > 0.5
    if pad is not None:
        pad = patch_padding(pad, size).permute(0, 2, 1).flatten(0, 1)
    return LatentGroup(size, share, [f_bc],
                       value_targets(x_norm, size, forecast_len), keep, e_bc,
                       pad)


@torch.no_grad()
def forecaster_groups(backbone, x, forecast_len, pass_rows, **labels):
    """The one group of a batch of raw windows, for a backbone with one patch
    size and one head."""
    norm = backbone.rev_norm
    x_norm = x if norm is None else norm(x, mode="norm")
    pad = getattr(norm, "pad_mask", None)
    return [latent_group(backbone, x_norm, backbone.W, forecast_len, pass_rows,
                         None if pad is None else ~pad, pad, **labels)]


@torch.no_grad()
def bank_groups(backbone, x, sizes, pass_rows, **labels):
    """The groups of a batch of raw windows for a head bank (#412): each row
    has its patch size and its split (:func:`bank_training_inputs`), and the
    head of size P decodes P values."""
    x_norm, drawn, keep = bank_training_inputs(backbone, x,
                                               labels.get("freq_ids"), sizes)
    pad = getattr(backbone.rev_norm, "pad_mask", None)
    groups = []
    for size, rows in patch_size_groups(drawn).items():
        rows = rows.to(x.device)
        groups.append(latent_group(
            backbone, x_norm[rows], size, size, pass_rows, take(keep, rows),
            take(pad, rows), share=len(rows) / len(x),
            **{k: take(v, rows) for k, v in labels.items()}))
    return groups


@contextlib.contextmanager
def row_draws(seed, step):
    """The random state of the draws of the rows of one step (the patch size
    and the split of a head bank). It comes from the seed of the stream and
    from the step, so all heads of a stream see the same rows. The state
    outside does not move."""
    state = np.random.SeedSequence([seed, step]).generate_state(1, np.uint64)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(state[0]) >> 1)
        yield


def copy_loss(head, group, j):
    """The pinball loss of copy ``j`` of a group."""
    latents, n = group.copies[j], group.targets.shape[1] - j
    if n < 1:
        raise ValueError(f"depth {j} leaves no target in a window of "
                         f"{latents.shape[1]} patches")
    preds, targets = head(latents)[:, :n], group.targets[:, j:]
    return (quantile_loss(preds, targets) if group.keep is None
            else masked_quantile_loss(preds, targets, group.keep[:, j:]))


def copy_losses(head, group, depth):
    """``(depth + 1,)``: the pinball loss of each copy 0 .. ``depth``."""
    return torch.stack([copy_loss(head, group, j) for j in range(depth + 1)])


def latent_copy_loss(head, groups, j):
    """The loss of copy ``j`` of a batch, for one head or for a head bank. A
    group counts with its share of the rows."""
    bank = isinstance(head, ForecastingHeadBank)
    return sum(group.share * copy_loss(
        head.head_for(group.size) if bank else head, group, j)
        for group in groups)


def copy_weights(depth, share=None):
    """The weight of each copy 0 .. ``depth`` in the loss of a run. Copy 0 has
    the weight ``1 - share``, and the copies 1 .. K together have ``share``.
    None: each copy has the same weight."""
    if share is None or depth == 0:
        return [1 / (depth + 1)] * (depth + 1)
    return [1 - share] + [share / depth] * depth


def copy_mean(losses, share=None):
    """The loss of a run, from the losses of its copies 0 .. K, with the
    weights of :func:`copy_weights`."""
    weights = copy_weights(len(losses) - 1, share)
    return sum(w * loss for w, loss in zip(weights, losses))


def latent_head_losses(head, groups, depth):
    """``(depth + 1,)``: the loss of each copy of a batch, for one head or for
    a head bank. A group counts with its share of the rows. The loss of a run
    is :func:`copy_mean` of them."""
    bank = isinstance(head, ForecastingHeadBank)
    return sum(group.share * copy_losses(
        head.head_for(group.size) if bank else head, group, depth)
        for group in groups)
