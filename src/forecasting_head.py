"""
Forecasting head for contrastive time-series backbone.

Decodes backbone forecaster latents into future normalized values.
Mirrors the GRURecoveryHead architecture from src/recovery.py but outputs
forecast_len values instead of ARMA parameters.

At patch position t, f_flat[:, t, :] represents what comes NEXT after patch t.
The ForecastingHead decodes this into the next forecast_len actual (normalized)
values: x_norm[(t+1)*W : (t+1)*W + forecast_len].

Supports multiple rollout strategies:
  A1: value-space rollout with 128-value head (original baseline)
  A2: value-space rollout with W-value head
  B1: latent-space rollout, decode all at end
  B2: latent-space rollout, decode each step with 128-head, crop to W
  B3: latent-space rollout, decode every 8 tokens (non-overlapping 128)
  B4: latent-space rollout, decode each step with W-head
"""

import math

import numpy as np
import torch
import torch.nn as nn

from .nan_debug import PROBE
from .norm import RevMeanStdNorm, leading_zero_count, patch_padding
from .patch_size import MIN_TIME_PATCHES, draw_patch_sizes, patch_size_choices


W = 16  # Patch size (must match backbone)
FORECAST_LEN = 128  # Output horizon per patch


class ForecastingHead(nn.Module):
    """GRU-based head: decodes backbone forecaster latents into future values.

    Input: (B*C, T, H) - sequence of forecaster latents per channel
    Output: (B*C, T, forecast_len) - predicted next forecast_len normalized values

    At position t, predicts x_norm[(t+1)*W : (t+1)*W + forecast_len].
    """

    def __init__(self, H=512, hidden_dim=128, num_gru_layers=2,
                 forecast_len=128, dropout=0.1):
        super().__init__()
        self.forecast_len = forecast_len

        # Project down from H to hidden_dim first (saves GRU parameters)
        self.input_proj = nn.Sequential(
            nn.Linear(H, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0.0,
            bidirectional=True,
        )

        gru_out_dim = hidden_dim * 2  # bidirectional

        self.output_layers = nn.Sequential(
            nn.Linear(gru_out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.forecast_head = nn.Linear(hidden_dim, forecast_len)

    def forward(self, x):
        """x: (B*C, T, H) -> (B*C, T, forecast_len)"""
        x = self.input_proj(x)
        gru_out, _ = self.gru(x)
        features = self.output_layers(gru_out)
        return self.forecast_head(features)


# Standard 9 quantile levels used by GIFT-Eval.
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class QuantileForecastingHead(nn.Module):
    """Same GRU trunk as ForecastingHead but outputs Q quantile predictions.

    Input: (B*C, T, H)
    Output: (B*C, T, num_quantiles, forecast_len)

    Trained with pinball loss averaged over quantiles. Median (q=0.5) gives
    the point forecast comparable to the MSE head. Other quantiles let the
    model express uncertainty (which the MSE head couldn't, leading to the
    amplitude-damping failure noted in the 2026-04-27_periodic-synth-mix report).
    """

    def __init__(self, H=512, hidden_dim=128, num_gru_layers=2,
                 forecast_len=128, dropout=0.1,
                 quantile_levels=QUANTILE_LEVELS):
        super().__init__()
        self.forecast_len = forecast_len
        self.quantile_levels = list(quantile_levels)
        self.num_quantiles = len(self.quantile_levels)

        self.input_proj = nn.Sequential(
            nn.Linear(H, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0.0,
            bidirectional=True,
        )
        gru_out_dim = hidden_dim * 2

        self.output_layers = nn.Sequential(
            nn.Linear(gru_out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Output: forecast_len * num_quantiles values per (B*C, T) position.
        self.forecast_head = nn.Linear(
            hidden_dim, forecast_len * self.num_quantiles)

    def forward(self, x):
        """x: (B*C, T, H) -> (B*C, T, num_quantiles, forecast_len)"""
        x = self.input_proj(x)
        gru_out, _ = self.gru(x)
        features = self.output_layers(gru_out)
        flat = self.forecast_head(features)                  # (..., Q*L)
        BC, T, _ = flat.shape
        return flat.view(BC, T, self.num_quantiles, self.forecast_len)


class TransformerQuantileForecastingHead(nn.Module):
    """N-layer transformer head on backbone latents.

    Mirrors the backbone's depth+width by default (H=384, num_layers=6,
    nhead=6, ffn_mult=4) — same representational surface as the backbone
    but trained from scratch with Moirai-style HP and cosine LR. Pre-norm,
    GELU, dropout=0.1.

    Causality (``causal=True``, default) imposes a triangular mask so the
    head can't peek at future tokens — matches the backbone's
    training-time causality. With ``causal=False`` the head sees the full
    sequence both directions. For predictions further than W=16 ahead
    (``forecast_len > W``), the bidir variant is necessary so the head
    can use ``f_t, f_{t+1}, …, f_{t+k}`` to reconstruct multiple future
    patches from position t (the eval-time B1/B2/B3 strategies feed the
    head a [encoder_ctx, rolled_f] sequence to maintain this access).

    Input:  (B*C, T, H) backbone latents
    Output: (B*C, T, num_quantiles, forecast_len)
    """

    def __init__(self, H=384, num_layers=6, nhead=6, ffn_mult=4.0,
                 forecast_len=16, dropout=0.1, causal=True,
                 quantile_levels=QUANTILE_LEVELS, **_unused):
        super().__init__()
        self.forecast_len = forecast_len
        self.causal = causal
        self.quantile_levels = list(quantile_levels)
        self.num_quantiles = len(self.quantile_levels)

        layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=nhead,
            dim_feedforward=int(ffn_mult * H),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(H)
        self.forecast_head = nn.Linear(
            H, forecast_len * self.num_quantiles)

    def features(self, x, src_mask=None):
        """The trunk of the head: the transformer and the norm, ``(B*C, T,
        H)``. The output layer reads it. A block head (:mod:`src.block_head`)
        shares this trunk between its output layers.

        ``src_mask``: optional `(T, T)` bool mask (True = block). When
        provided, overrides ``self.causal`` and is used as-is. Used by
        the trainer's ``e_then_f`` path to build a mixed mask that
        prevents the head from peeking at future encoder latents.
        """
        if src_mask is not None:
            x = self.transformer(x, mask=src_mask, is_causal=False)
        elif self.causal:
            T = x.size(1)
            causal = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            x = self.transformer(x, mask=causal, is_causal=True)
        else:
            x = self.transformer(x)
        return self.norm(x)

    def forward(self, x, src_mask=None):
        """Run the head's transformer + output projection."""
        flat = self.forecast_head(self.features(x, src_mask))
        BC, T_out, _ = flat.shape
        return flat.view(BC, T_out, self.num_quantiles, self.forecast_len)


class TransformerGaussianForecastingHead(nn.Module):
    """Same trunk as TransformerQuantileForecastingHead but a Gaussian
    per-position output (μ, log σ²) trained with NLL.

    Round 5 + 7 showed the 9-bin pinball quantile loss plateaus at
    ~0.192 ema across every transformer variant — strong evidence the
    loss surface itself has hit a noise floor. This head outputs only
    2 numbers per forecast step (mean and log-variance) and trains with
    Gaussian NLL: smooth gradient everywhere, closed-form quantiles via
    inverse normal CDF at eval time, dramatically fewer outputs.

    Input:  (B*C, T, H) backbone latents
    Output: (mu, log_var) each shape (B*C, T, forecast_len)
    """

    def __init__(self, H=384, num_layers=6, nhead=6, ffn_mult=4.0,
                 forecast_len=16, dropout=0.1, causal=True,
                 quantile_levels=QUANTILE_LEVELS, **_unused):
        super().__init__()
        self.forecast_len = forecast_len
        self.causal = causal
        # Gaussian heads still expose `quantile_levels` so eval-side
        # `_gaussian_to_quantiles` knows which inverse-CDF points to emit.
        self.quantile_levels = list(quantile_levels)
        self.num_quantiles = len(self.quantile_levels)

        layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=nhead,
            dim_feedforward=int(ffn_mult * H),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(H)
        # 2 outputs per forecast step: μ and log σ².
        self.forecast_head = nn.Linear(H, forecast_len * 2)

    def forward(self, x, src_mask=None):
        if src_mask is not None:
            x = self.transformer(x, mask=src_mask, is_causal=False)
        elif self.causal:
            T = x.size(1)
            causal = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            x = self.transformer(x, mask=causal, is_causal=True)
        else:
            x = self.transformer(x)
        x = self.norm(x)
        flat = self.forecast_head(x)                          # (BC, T, 2*L)
        BC, T_out, _ = flat.shape
        out = flat.view(BC, T_out, 2, self.forecast_len)
        mu = out[:, :, 0, :]                                  # (BC, T, L)
        log_var = out[:, :, 1, :]
        return mu, log_var

    @torch.no_grad()
    def to_quantiles(self, mu, log_var):
        """Convert (μ, log σ²) → 9 quantile values via inverse normal CDF.

        Returns shape (BC, T, num_quantiles, forecast_len). Same layout as
        the quantile heads' forward output, so existing forecast_B4 code
        can consume it after this conversion.
        """
        sigma = torch.exp(0.5 * log_var).clamp(min=1e-6)
        # Inverse standard-normal CDF at each quantile level.
        levels = torch.tensor(
            self.quantile_levels, device=mu.device, dtype=mu.dtype)
        z = torch.special.ndtri(levels)                       # (Q,)
        # broadcast: (BC,T,1,L) + (BC,T,1,L) * (Q,1) → (BC,T,Q,L)
        return mu.unsqueeze(-2) + sigma.unsqueeze(-2) * z.view(-1, 1)


def build_e_then_f_mask(T_e: int, T_f: int, device=None) -> torch.Tensor:
    """Mask for the [e_0..e_{T_e-1}, f_0..f_{T_f-1}] training-time input.

    The head's output at position ``T_e + p_f`` (f-block at index p_f,
    decoding patch p_f+1) must not see ``e_{p_f+1}`` — the encoder
    latent that encodes the *target* patch — otherwise it can copy the
    answer directly. With multi-layer transformers, blocking only the
    direct attention path is insufficient: layer-1 outputs at e-rows
    that ARE allowed to see future e-cols would absorb that info, and
    f-rows in layer 2+ would receive it indirectly. So we need every
    row to be causal:

      - e-block rows: causal within e (e-row r attends to e-cols 0..r),
        no attention to the f-block.
      - f-block rows at relative pos p_f = r - T_e:
          * e-block cols c < T_e: allowed iff c <= p_f (block c >= p_f+1
            including transitive routes — see e-block causality above).
          * f-block cols c >= T_e: causal within f (c <= r).

    Returns a `(T_e+T_f, T_e+T_f)` bool tensor where True = block.
    """
    total = T_e + T_f
    rows = torch.arange(total, device=device).unsqueeze(1)            # (total, 1)
    cols = torch.arange(total, device=device).unsqueeze(0)            # (1, total)
    is_e_row = rows < T_e
    is_e_col = cols < T_e
    e_to_e = is_e_row & is_e_col & (cols <= rows)         # causal within e
    f_to_e = (~is_e_row) & is_e_col & (cols <= rows - T_e)
    f_to_f = (~is_e_row) & (~is_e_col) & (cols <= rows)
    allowed = e_to_e | f_to_e | f_to_f
    return ~allowed


# The input layouts of a forecast head at training (--head-train-input).
HEAD_TRAIN_INPUTS = ("f_only", "e_then_f")


def forecast_head_input(backbone, x, f_bc, layout, e_bc=None, **kwargs):
    """``(sequence, mask, start)``: the input of a forecast head, its mask,
    and the position of its first decoded latent.

    ``'f_only'``: the forecaster latents f_0..f_{T-1}, no mask, start 0.
    ``'e_then_f'``: [e_0..e_{T-1}, f_0..f_{T-1}] under
    :func:`build_e_then_f_mask`, start T. It is the layout that
    :func:`forecast_B4` decodes: the encoder latents of the context, then
    the rolled forecaster latents. ``e_bc``: the encoder latents of ``x``
    from the pass that gave ``f_bc`` (:func:`extract_forecaster_latents` with
    ``with_encoder=True``). None runs the encoder again, with ``kwargs``
    going to :func:`extract_encoder_latents`.
    """
    if layout not in HEAD_TRAIN_INPUTS:
        raise ValueError(f"head input layout must be one of "
                         f"{HEAD_TRAIN_INPUTS}; got {layout!r}")
    if layout == "f_only":
        return f_bc, None, 0
    if e_bc is None:
        e_bc, _ = extract_encoder_latents(backbone, x, **kwargs)
    mask = build_e_then_f_mask(e_bc.size(1), f_bc.size(1), device=f_bc.device)
    return torch.cat([e_bc, f_bc], dim=1), mask, e_bc.size(1)


def decode_forecast_head(head, seq, mask, start, *args):
    """The output of ``head`` on ``seq`` from position ``start`` on, from
    :func:`forecast_head_input`. ``args`` come before the mask (the members
    of a frequency family). A Gaussian head gives a ``(mu, log_var)`` pair."""
    out = head(seq, *args, **({} if mask is None else {"src_mask": mask}))
    if isinstance(out, tuple):
        return tuple(part[:, start:] for part in out)
    return out[:, start:]


def gaussian_nll_loss(mu, log_var, target):
    """Per-step Gaussian NLL: 0.5 * (log(2π) + log σ² + (y-μ)² / σ²).

    Args:
        mu:      (..., forecast_len)  predicted means
        log_var: (..., forecast_len)  predicted log-variances
        target:  (..., forecast_len)  ground-truth values

    Returns:
        Scalar mean NLL.
    """
    inv_var = (-log_var).exp()
    return 0.5 * (math.log(2 * math.pi) + log_var
                  + (target - mu).pow(2) * inv_var).mean()


class LinearForecastingHead(nn.Module):
    """Single Linear over backbone latents (no GRU/MLP). Diagnostic baseline.

    If a single Linear matches the GRU head's GIFT-Eval score, head capacity
    isn't the bottleneck and effort should go to schedule + HP.

    Input:  (B*C, T, H) backbone latents
    Output: (B*C, T, forecast_len)
    """

    def __init__(self, H=512, forecast_len=128, **_unused):
        super().__init__()
        self.forecast_len = forecast_len
        self.forecast_head = nn.Linear(H, forecast_len)

    def forward(self, x):
        return self.forecast_head(x)


class LinearQuantileForecastingHead(nn.Module):
    """Linear-probe variant of QuantileForecastingHead.

    Input:  (B*C, T, H)
    Output: (B*C, T, num_quantiles, forecast_len)
    """

    def __init__(self, H=512, forecast_len=128,
                 quantile_levels=QUANTILE_LEVELS, **_unused):
        super().__init__()
        self.forecast_len = forecast_len
        self.quantile_levels = list(quantile_levels)
        self.num_quantiles = len(self.quantile_levels)
        self.forecast_head = nn.Linear(
            H, forecast_len * self.num_quantiles)

    def forward(self, x):
        flat = self.forecast_head(x)
        BC, T, _ = flat.shape
        return flat.view(BC, T, self.num_quantiles, self.forecast_len)


# The norms of the residual blocks of a ResidualBlockQuantileHead.
BLOCK_NORMS = ("none", "layer", "final", "sphere")


class LatentResidualBlock(nn.Module):
    """One residual layer on a latent, as the FFN layer of a transformer:
    ``x + output_layer(SiLU(hidden_layer(norm(x))))``. ``norm`` is a LayerNorm
    or nothing. ``gated`` (SwiGLU): the hidden units are the product of the
    SiLU and a linear gate. The dropout is on the hidden units and on the
    output."""

    def __init__(self, H, hidden, norm="none", dropout=0.0, gated=False):
        super().__init__()
        self.norm = nn.LayerNorm(H) if norm == "layer" else nn.Identity()
        self.hidden_layer = nn.Sequential(nn.Linear(H, hidden), nn.SiLU(),
                                          nn.Dropout(dropout))
        self.output_layer = nn.Linear(hidden, H)
        self.dropout = nn.Dropout(dropout)
        self.gate_layer = nn.Linear(H, hidden) if gated else None

    def forward(self, x):
        hidden = gated_hidden(self.hidden_layer, self.gate_layer,
                              self.norm(x))
        return x + self.dropout(self.output_layer(hidden))


def gated_hidden(hidden_layer, gate_layer, x):
    """The hidden units of a residual block: ``hidden_layer(x)``, times the
    linear ``gate_layer(x)`` when the block has one."""
    hidden = hidden_layer(x)
    return hidden if gate_layer is None else hidden * gate_layer(x)


class ResidualBlockQuantileHead(nn.Module):
    """The residual block of TimesFM as a decoder of one latent (#486): the
    block of the TimesFM patch encoder (#482) in the other direction.

    out = output_layer(SiLU(hidden_layer(norm(x)))) + residual_layer(x).
    With ``num_blocks`` N > 1, N - 1 :class:`LatentResidualBlock` of the same
    hidden width come before it, and each one adds to the latent, as in a
    transformer. ``norm`` (:data:`BLOCK_NORMS`): 'none', 'layer' (a LayerNorm
    before each block, on its branch), 'final' (the same, and the last
    LayerNorm is on the linear branch too) or 'sphere' (after each latent
    block, the latent goes back to the norm sqrt(H)). ``dropout`` is in each
    block. ``gated`` is the SwiGLU of each block, also the last one.
    The output at position t depends on the latent at position t only. The
    hidden width is ``hidden_dim``, H by default. The module names are the
    names of TimesFM, so the keys of a head file name this head.

    Input:  (B*C, T, H)
    Output: (B*C, T, num_quantiles, forecast_len)
    """

    def __init__(self, H=512, forecast_len=16, hidden_dim=None,
                 quantile_levels=QUANTILE_LEVELS, num_blocks=1, norm="none",
                 dropout=0.0, gated=False):
        super().__init__()
        self.forecast_len = forecast_len
        self.quantile_levels = list(quantile_levels)
        self.num_quantiles = len(self.quantile_levels)
        hidden, out = hidden_dim or H, forecast_len * self.num_quantiles
        self.hidden_layer = nn.Sequential(nn.Linear(H, hidden), nn.SiLU(),
                                          nn.Dropout(dropout))
        self.output_layer = nn.Linear(hidden, out)
        self.residual_layer = nn.Linear(H, out)
        pre_norm = "layer" if norm in ("layer", "final") else "none"
        self.norm = nn.Identity() if pre_norm == "none" else nn.LayerNorm(H)
        self.latent_blocks = nn.ModuleList(
            LatentResidualBlock(H, hidden, pre_norm, dropout, gated)
            for _ in range(num_blocks - 1))
        self.gate_layer = nn.Linear(H, hidden) if gated else None
        # Buffers, so the keys of a head file name these two forms too.
        self.register_buffer("latent_sphere", torch.tensor(True)
                             if norm == "sphere" else None)
        self.register_buffer("final_norm", torch.tensor(True)
                             if norm == "final" else None)

    def forward(self, x):
        for block in self.latent_blocks:
            x = block(x)
            if self.latent_sphere is not None:
                x = x * (math.sqrt(x.shape[-1]) / x.norm(
                    dim=-1, keepdim=True).clamp_min(1e-12))
        branch = self.norm(x)
        hidden = gated_hidden(self.hidden_layer, self.gate_layer, branch)
        flat = (self.output_layer(hidden)
                + self.residual_layer(x if self.final_norm is None else branch))
        return flat.unflatten(-1, (self.num_quantiles, self.forecast_len))

    def decode_from(self, seq, start):
        """The decode of the latents from position ``start`` on
        (:func:`_b_variant_decode`). It reads no latent before ``start``."""
        return self(seq[:, start:])


def quantile_loss(predicted, target, quantile_levels=QUANTILE_LEVELS):
    """Pinball loss summed over quantiles, averaged over the rest.

    Args:
        predicted: (..., num_quantiles, forecast_len)
        target:    (..., forecast_len) or (..., 1, forecast_len)
        quantile_levels: iterable of Q levels in (0, 1).

    Returns:
        scalar loss = mean over (..., forecast_len) of average over Q of
        ``q * relu(target - pred)  +  (1-q) * relu(pred - target)``.
    """
    if target.dim() == predicted.dim() - 1:
        target = target.unsqueeze(-2)                       # (..., 1, L)
    err = target - predicted                                 # (..., Q, L)
    q = predicted.new_tensor(list(quantile_levels)).view(
        *([1] * (predicted.dim() - 2)), -1, 1)               # (..., Q, 1)
    # max(q*err, (q-1)*err) is the standard pinball form, equivalent to
    # q*relu(err) + (1-q)*relu(-err) when err ∈ R.
    return torch.maximum(q * err, (q - 1) * err).mean()


def extract_forecaster_latents(backbone, x, freq_ids=None,
                                seasonality_ids=None, patch_size=None,
                                normalised=False, with_encoder=False):
    """Extract f_lat from backbone for forecasting head input.

    Applies RevEWMNorm, patches the input (incl. patch-stats, freq-emb,
    and seasonality-emb if configured), and runs the transformer to get
    the forecaster latents (``f_flat``).

    Args:
        backbone: frozen ConfigurableModel
        x: (B, T_raw, C) raw input tensor
        freq_ids: LongTensor (B,) of freq class ids when the backbone has a
            freq embedding. Defaults to class 0 (unknown) if missing.
        seasonality_ids: LongTensor (B,) of seasonality class ids when the
            backbone has a seasonality embedding. Defaults to class 0
            (unknown) if missing.
        patch_size: the patch size a multi-patch backbone reads (#417).
            None reads the backbone's one size, W.
        normalised: True when ``x`` is already normalised (#421): the
            normaliser does not run, and its statistics stay as they are.
        with_encoder: True also returns the encoder latents of the same pass,
            ``(f_flat, x_norm, e_bc)``. They are the latents of
            :func:`extract_encoder_latents`, bit for bit, with no second
            pass of the patch encoder.
    """
    size_kwarg = {} if patch_size is None else {"patch_size": patch_size}
    with torch.no_grad():
        if backbone.rev_norm is not None and not normalised:
            x_norm = backbone.rev_norm(x, mode='norm')
        else:
            x_norm = x

        B = x_norm.shape[0]
        if (getattr(backbone, 'freq_embedding', None) is not None
                and freq_ids is None):
            default = int(getattr(backbone, '_eval_freq_id', 0))
            freq_ids = torch.full((B,), default, dtype=torch.long, device=x.device)
        if (getattr(backbone, 'seasonality_embedding', None) is not None
                and seasonality_ids is None):
            default = int(getattr(backbone, '_eval_seasonality_id', 0))
            seasonality_ids = torch.full((B,), default, dtype=torch.long, device=x.device)

        xr = backbone.prepare_encoder_input(
            x_norm, freq_ids=freq_ids, seasonality_ids=seasonality_ids,
            **size_kwarg)

        f_flat, e_bc = backbone.transformer(xr)

    if with_encoder:
        return f_flat.detach(), x_norm.detach(), e_bc.detach()
    return f_flat.detach(), x_norm.detach()


def compute_valid_targets(x_norm, W=16, forecast_len=128):
    """Extract targets for training: normalized values after each valid patch.

    For patch t, the target is x_norm[:, (t+1)*W : (t+1)*W + forecast_len, :].
    Valid patches are those where (t+1)*W + forecast_len <= T_raw.

    This is the PREDICTION target: the head predicts future values.

    Args:
        x_norm: (B, T_raw, C) normalized input
        W: patch size
        forecast_len: number of future values to predict

    Returns:
        targets: (B*C, T_valid, forecast_len) target values
        T_valid: number of patches with valid targets
    """
    B, T_raw, C = x_norm.shape
    T = T_raw // W

    # (t+1)*W + forecast_len <= T_raw  =>  t <= T_raw/W - 1 - forecast_len/W
    # t_max = floor((T_raw - forecast_len) / W) - 1
    T_valid = (T_raw - forecast_len) // W  # number of valid patches (t=0..T_valid-1)

    # Extract targets for each valid patch
    # targets[b, c, t, :] = x_norm[b, (t+1)*W : (t+1)*W + forecast_len, c]
    targets = []
    for t in range(T_valid):
        start = (t + 1) * W
        end = start + forecast_len
        # x_norm[:, start:end, :] is (B, forecast_len, C)
        targets.append(x_norm[:, start:end, :])

    # Stack: (T_valid, B, forecast_len, C) -> permute to (B, C, T_valid, forecast_len)
    targets = torch.stack(targets, dim=0)  # (T_valid, B, forecast_len, C)
    targets = targets.permute(1, 3, 0, 2)  # (B, C, T_valid, forecast_len)
    targets = targets.reshape(B * C, T_valid, forecast_len)

    return targets, T_valid


def valid_target_keep(pad_mask, W=16, forecast_len=128):
    """``(B*C, T_valid, forecast_len)`` bool, laid out as the targets of
    :func:`compute_valid_targets`: True where a target is a real value and
    not left zero padding (#419). ``pad_mask`` is ``RevEWMNorm.pad_mask``."""
    pad_targets, _ = compute_valid_targets(pad_mask.float(), W=W,
                                           forecast_len=forecast_len)
    return pad_targets < 0.5


def compute_reconstruction_targets(x_norm, W=16, output_len=16, mode='forecaster'):
    """Extract RECONSTRUCTION targets: the values a latent represents.

    Unlike compute_valid_targets (which extracts PREDICTION targets),
    this extracts the values that each latent position actually encodes:

    - mode='forecaster': f[t] ≈ e[t+1], so target is patch t+1 values.
      target[t] = x_norm[(t+1)*W : (t+1)*W + output_len]
    - mode='encoder': e[t] encodes patch t, so target is patch t values.
      target[t] = x_norm[t*W : t*W + output_len]

    Args:
        x_norm: (B, T_raw, C) normalized input
        W: patch size
        output_len: values per position (W=16 for single-patch, 128 for multi-patch)
        mode: 'forecaster' (target=patch t+1) or 'encoder' (target=patch t)

    Returns:
        targets: (B*C, T_valid, output_len) target values
        T_valid: number of valid positions
    """
    B, T_raw, C = x_norm.shape
    T = T_raw // W

    if mode == 'forecaster':
        # f[t] represents patch t+1: target starts at (t+1)*W
        # Valid: (t+1)*W + output_len <= T_raw => t <= T_raw/W - 1 - output_len/W
        T_valid = (T_raw - output_len) // W  # patches t=0..T_valid-1
        targets = []
        for t in range(T_valid):
            start = (t + 1) * W
            end = start + output_len
            targets.append(x_norm[:, start:end, :])
    elif mode == 'encoder':
        # e[t] represents patch t: target starts at t*W
        # Valid: t*W + output_len <= T_raw => t <= T_raw/W - output_len/W
        T_valid = (T_raw - output_len) // W + 1  # patches t=0..T_valid-1
        # But we also need t < T (total patches)
        T_valid = min(T_valid, T)
        targets = []
        for t in range(T_valid):
            start = t * W
            end = start + output_len
            targets.append(x_norm[:, start:end, :])
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'forecaster' or 'encoder'.")

    targets = torch.stack(targets, dim=0)  # (T_valid, B, output_len, C)
    targets = targets.permute(1, 3, 0, 2)  # (B, C, T_valid, output_len)
    targets = targets.reshape(B * C, T_valid, output_len)

    return targets, T_valid


def forecast_autoregressive(backbone, head, x_context, horizon, device):
    """Produce a forecast of length `horizon` given context x_context.

    Uses sliding window: encode context, predict 128 steps, shift window
    by 128, repeat until horizon is covered.

    Args:
        backbone: frozen ConfigurableModel
        head: trained ForecastingHead
        x_context: (1, T_context, C) or (T_context, C) context series
        horizon: total number of future steps to predict
        device: torch device

    Returns:
        forecast: (horizon, C) numpy array of predicted values (in original scale)
    """
    forecast_len = head.forecast_len
    W_bb = backbone.W
    T_raw = x_context.shape[-2] if x_context.dim() >= 2 else x_context.shape[0]

    # Ensure 3D: (1, T_context, C)
    if x_context.dim() == 2:
        x_context = x_context.unsqueeze(0)
    if x_context.dim() != 3:
        raise ValueError(f"Expected 2D or 3D input, got {x_context.dim()}D")

    x_context = x_context.to(device).float()
    B, T_ctx, C = x_context.shape
    assert B == 1, "Autoregressive forecast only supports batch size 1"

    all_preds = []
    remaining = horizon
    current_context = x_context.clone()

    while remaining > 0:
        with torch.no_grad():
            # Extract forecaster latents
            f_bc, x_norm = extract_forecaster_latents(backbone, current_context)
            # f_bc: (C, T, H) since B=1

            # Run forecasting head
            pred_norm = head(f_bc)  # (C, T, forecast_len)

            # Use the LAST patch position's prediction (most informed)
            pred_last = pred_norm[:, -1, :]  # (C, forecast_len)

            # Denormalize: use EMA stats at the end of context
            # backbone.rev_norm.mean/stdev are (1, T_ctx, C) after the norm call
            if backbone.rev_norm is not None and backbone.rev_norm.mean is not None:
                last_mean = backbone.rev_norm.mean[:, -1:, :]  # (1, 1, C)
                last_stdev = backbone.rev_norm.stdev[:, -1:, :]  # (1, 1, C)
                # pred_last is (C, forecast_len), stats are (1, 1, C)
                # Reshape stats to (C, 1) for broadcasting
                last_mean_c = last_mean.squeeze(0).squeeze(0).unsqueeze(1)  # (C, 1)
                last_stdev_c = last_stdev.squeeze(0).squeeze(0).unsqueeze(1)  # (C, 1)
                pred_actual = pred_last * last_stdev_c.clamp(min=1e-5) + last_mean_c
            else:
                pred_actual = pred_last

            # pred_actual: (C, forecast_len) -> take what we need
            n_take = min(forecast_len, remaining)
            chunk = pred_actual[:, :n_take]  # (C, n_take)
            all_preds.append(chunk.cpu())

            remaining -= n_take

            if remaining > 0:
                # Shift context window: drop first forecast_len points,
                # append predicted values
                # chunk is (C, n_take) -> reshape to (1, n_take, C)
                new_values = pred_actual[:, :forecast_len].T.unsqueeze(0)  # (1, forecast_len, C)
                # Slide context: drop oldest forecast_len steps, append new
                current_context = torch.cat([
                    current_context[:, forecast_len:, :],
                    new_values
                ], dim=1)

    # Concatenate all chunks: list of (C, n_i) -> (C, horizon)
    forecast = torch.cat(all_preds, dim=1)  # (C, horizon)
    forecast = forecast.T.numpy()  # (horizon, C)

    return forecast


# ============================================================================
# Latent-space rollout infrastructure
# ============================================================================

def extract_encoder_latents(backbone, x, freq_ids=None, seasonality_ids=None,
                            patch_size=None, normalised=False):
    """Extract encoder latents e[t] and RevEWMNorm stats.

    Returns the same tensor used as the contrastive target ``o_lat``
    during training: patch encoder output + any causal encoder layers
    (``backbone.transformer.encoder_layers``). When ``encoder_layers`` is
    empty (baseline runs with ``num_encoder_layers=0``), this collapses
    to the original patch-encoder-only behaviour and is bit-identical to
    pre-encoder-stage checkpoints.

    Args:
        backbone: frozen ConfigurableModel
        x: (B, T_raw, C) raw input tensor
        freq_ids, seasonality_ids: optional LongTensors (B,). When the
            backbone has the corresponding embedding configured but the
            id tensor is missing, falls back to class 0 (unknown).
        patch_size: the patch size a multi-patch backbone reads (#417,
            #412). None reads the backbone's one size, W.
        normalised: True when ``x`` is already normalised (#425), as in
            :func:`extract_forecaster_latents`: the normaliser does not
            run, and its statistics stay as they are.

    Returns:
        e_bc: (B*C, T, H) encoder latents (detached)
        x_norm: (B, T_raw, C) normalized input
    """
    size_kwarg = {} if patch_size is None else {"patch_size": patch_size}
    with torch.no_grad():
        if backbone.rev_norm is not None and not normalised:
            x_norm = backbone.rev_norm(x, mode='norm')
        else:
            x_norm = x

        B = x_norm.shape[0]
        if (getattr(backbone, 'freq_embedding', None) is not None
                and freq_ids is None):
            default = int(getattr(backbone, '_eval_freq_id', 0))
            freq_ids = torch.full((B,), default, dtype=torch.long, device=x.device)
        if (getattr(backbone, 'seasonality_embedding', None) is not None
                and seasonality_ids is None):
            default = int(getattr(backbone, '_eval_seasonality_id', 0))
            seasonality_ids = torch.full((B,), default, dtype=torch.long, device=x.device)

        xr = backbone.prepare_encoder_input(
            x_norm, freq_ids=freq_ids, seasonality_ids=seasonality_ids,
            **size_kwarg)

        e = backbone.transformer.input_to_latent(xr)  # (B, T, C, H)
        # --latent-sphere: the encoder reads e on the sphere, as the training forward
        # (TransformerBlock.forward) does. A no-op without the sphere.
        sphere = getattr(backbone.transformer, 'sphere', None)
        if sphere is not None:
            e = sphere(e)
        B, T, C, H = e.size()
        e_bc = e.permute(0, 2, 1, 3).reshape(B * C, T, H)

        encoder_layers = getattr(backbone.transformer, 'encoder_layers', None)
        if encoder_layers is not None and len(encoder_layers) > 0:
            mask = backbone.transformer.causal_mask
            if mask is None or mask.size(0) != T:
                mask = backbone.transformer._generate_square_subsequent_mask(T).to(e_bc.device)
                backbone.transformer.causal_mask = mask
            for layer in encoder_layers:
                e_bc = layer(e_bc, tgt_mask=mask, tgt_is_causal=True)

    return e_bc.detach(), x_norm.detach()


def extract_teacher_encoder_latents(backbone, x, freq_ids=None,
                                    seasonality_ids=None):
    """EMA-teacher counterpart of :func:`extract_encoder_latents` (#388).

    Same output layout, and the same input preparation: normalisation,
    patching and the freq / seasonality embedding tables are the student's,
    because the teacher covers only ``input_to_latent`` and the encoder
    stack. ``backbone.teacher_forward`` then runs those two from the EMA
    copies, falling back to the student's copy of whichever one is not under
    EMA. Use it to measure the teacher's ``h_t`` on the same probe batch as
    the student's, so the two drift curves are directly comparable.

    Raises RuntimeError when the backbone carries no teacher (built without
    ``ema_embedding`` / ``ema_encoder``).

    Returns:
        h_bc: (B*C, T, H) teacher encoder latents (detached)
        x_norm: (B, T_raw, C) normalized input
    """
    with torch.no_grad():
        if backbone.rev_norm is not None:
            x_norm = backbone.rev_norm(x, mode='norm')
        else:
            x_norm = x

        B = x_norm.shape[0]
        if (getattr(backbone, 'freq_embedding', None) is not None
                and freq_ids is None):
            default = int(getattr(backbone, '_eval_freq_id', 0))
            freq_ids = torch.full((B,), default, dtype=torch.long, device=x.device)
        if (getattr(backbone, 'seasonality_embedding', None) is not None
                and seasonality_ids is None):
            default = int(getattr(backbone, '_eval_seasonality_id', 0))
            seasonality_ids = torch.full((B,), default, dtype=torch.long, device=x.device)

        xr = backbone.prepare_encoder_input(
            x_norm, freq_ids=freq_ids, seasonality_ids=seasonality_ids)

        h = backbone.teacher_forward(xr)                 # (B, T, C, H)
        B, T, C, H = h.size()
        h_bc = h.permute(0, 2, 1, 3).reshape(B * C, T, H)

    return h_bc.detach(), x_norm.detach()


# How a rollout feeds each forecaster output back in as the next latent
# (--rollout-feedback of the eval).
ROLLOUT_FEEDBACKS = ("normalised", "raw")


def data_patches(backbone, shape):
    """``(B*C, T)`` bool: the patches that hold at least one value of the
    series, from the left-padding mask of the last normalisation
    (``rev_norm.pad_mask``, #419). None when the normaliser keeps no mask, or
    when its mask does not match ``shape`` (rows, patches)."""
    pad = getattr(getattr(backbone, "rev_norm", None), "pad_mask", None)
    rows, n = shape
    if pad is None or pad.dim() != 3 or pad.shape[1] % n:
        return None
    B, T_raw, C = pad.shape
    if B * C != rows:
        return None
    padded = pad.reshape(B, n, T_raw // n, C).all(2)              # (B, n, C)
    return ~padded.permute(0, 2, 1).reshape(rows, n)


def context_latent_norm(backbone, encoder_latents):
    """``(B*C, 1, 1)``: the mean norm of the encoder latents of the context
    patches that hold data (:func:`data_patches`). A context with no such
    patch takes the mean over all of its patches."""
    norms = encoder_latents.float().norm(dim=-1)                    # (BC, T)
    real = data_patches(backbone, norms.shape)
    mean_all = norms.mean(1)
    if real is None:
        return mean_all.view(-1, 1, 1)
    count = real.sum(1)
    mean_real = (norms * real).sum(1) / count.clamp_min(1)
    return torch.where(count > 0, mean_real, mean_all).view(-1, 1, 1)


def rollout_latent(backbone, encoder_latents, n_future_tokens, feedback=None):
    """Generate future forecaster latents via autoregressive rollout.

    Uses the backbone's causal transformer: since contrastive training
    makes f[t] ≈ e[t+1], we feed f[-1] back as the next encoder latent.

    ``feedback`` (:data:`ROLLOUT_FEEDBACKS`) says how. ``'normalised'``: the
    direction of the output, at the norm of the context latents
    (:func:`context_latent_norm`). L_align is a cosine: it trains the
    direction of f only. The encoder latents sit near a sphere (their norm
    moves by about 3% in a window), and a raw output is about 1.45 times
    longer, so a raw feedback grows at each step and the rollout freezes on
    one latent. ``'raw'``: the output as it is, as every rollout before this
    option. None reads ``backbone._rollout_feedback`` (the eval sets it),
    else ``'normalised'``. The function returns the raw outputs: the head
    decodes them, as it does at training.

    Each token runs `TransformerBlock.forecaster_forward` — the same
    forecaster operator the training forward and the training rollout depth
    (#373) compose, bottleneck projections included. `fp32_tail=False` keeps
    the eval precision policy this function has always run at: every layer at
    the ambient precision, no cast. #373 changes the training objective only.

    `cache_mask=False` for the same reason: the sequence grows by one token
    per step, so the length-keyed cache never hits, and the body this
    function ran before #373 built its mask locally and left module state
    alone. An eval rollout writes nothing to the backbone.

    Args:
        backbone: frozen ConfigurableModel (on correct device)
        encoder_latents: (B*C, T, H) encoder latents from context, in
            encoder-dim space (`dimension_e`).
        n_future_tokens: how many future latent tokens to generate

    Returns:
        future_f: (B*C, n_future_tokens, H) generated forecaster latents
            in encoder-dim space (post-up-proj), so they share the
            residual-stream dim with `encoder_latents` and can feed the
            decoding head unchanged.
    """
    feedback = feedback or getattr(backbone, "_rollout_feedback", "normalised")
    if feedback not in ROLLOUT_FEEDBACKS:
        raise ValueError(f"rollout feedback must be one of {ROLLOUT_FEEDBACKS}; "
                         f"got {feedback!r}")
    scale = (context_latent_norm(backbone, encoder_latents)
             if feedback == "normalised" else None)
    seq = encoder_latents  # (B*C, T, H) in dimension_e
    generated = []

    with torch.no_grad():
        for _ in range(n_future_tokens):
            # Run the forecaster on the current sequence (bypass the encoder
            # — we already have latents). x[:, -1, :] is f[-1] ≈ e[next].
            x = backbone.transformer.forecaster_forward(
                seq, fp32_tail=False, cache_mask=False)
            new_token = x[:, -1:, :]  # (B*C, 1, H)
            generated.append(new_token)

            # Append as next encoder latent (in dimension_e — matches `seq`).
            fed = new_token if scale is None else (
                new_token * (scale / new_token.float().norm(dim=-1, keepdim=True)
                             .clamp_min(1e-12))).to(seq.dtype)
            seq = torch.cat([seq, fed], dim=1)

    return torch.cat(generated, dim=1)  # (B*C, n_future_tokens, H)


def window_latent_norm(latents, pad=None):
    """``(B, 1, C, 1)``, detached: the mean norm of the latents ``(B, T, C,
    H)`` of each window over its patches that hold data. ``pad`` ``(B, T,
    C)`` marks the patches that do not (#419). A window with no such patch
    takes the mean over all of its patches. The training counterpart of
    :func:`context_latent_norm`."""
    norms = latents.detach().float().norm(dim=-1)                   # (B, T, C)
    mean_all = norms.mean(1, keepdim=True)
    if pad is None:
        return mean_all.unsqueeze(-1)
    real = ~pad.to(norms.device)
    count = real.sum(1, keepdim=True)
    mean_real = (norms * real).sum(1, keepdim=True) / count.clamp_min(1)
    return torch.where(count > 0, mean_real, mean_all).unsqueeze(-1)


def rollout_forecaster_latents(backbone, forecasted_latent, depth, scale=None,
                               return_raw=False):
    """f^(1) .. f^(k) — re-apply the forecaster to its own output (#373).

    The training loss ties f^(0)_t to h_{t+1} only, while the eval rolls the
    forecaster out on its own output. This composes the same operator
    (`TransformerBlock.forecaster_forward`, the one :func:`rollout_latent`
    composes) over the WHOLE sequence at once, so copy j gives f^(j)_t, which
    the rollout-depth objective ties to h_{t+1+j}.

    The pass runs the TRAINING precision policy (the default `fp32_tail`),
    the one that produced f^(0), and the caller hands over an fp32 f^(j-1) —
    the dtype the encoder boundary hands the depth-0 pass. So every depth
    walks the same numeric path as depth 0.

    Feeding f^(j-1) back in place of the encoder prefix is the fixed-point
    approximation of the eval rollout: it costs one dropped key per depth at
    the front of the attention context and buys a fully parallel pass over
    all t. Gradient flows through the chain — no detach between passes.

    ``scale`` ``(B, 1, C, 1)`` (:func:`window_latent_norm`) feeds each copy
    back with its direction at that norm, as :func:`rollout_latent` does
    under ``'normalised'``: L_align trains the direction of f only, and a raw
    f is longer than an encoder latent. None feeds the raw copy back, as
    every run before ``--train-rollout-feedback``.

    ``return_raw`` also returns the output of each depth before the latent
    sphere (--latent-sphere), which the l2_raw L_align reads:
    ``(depths, raw_depths)``. Each copy goes back in as without it.

    Args:
        backbone: ConfigurableModel whose `transformer` holds the forecaster.
        forecasted_latent: (B, T, C, H) f^(0), the training forward's output.
        depth: k, how many further applications to compose.
        scale: (B, 1, C, 1) norm of each fed-back copy, or None.

    Returns:
        list of k tensors (B, T, C, H), the raw outputs. Entry j−1 is f^(j).
    """
    if depth <= 0:
        return ([], []) if return_raw else []
    B, T, C, H = forecasted_latent.shape
    seq = forecasted_latent.permute(0, 2, 1, 3).reshape(B * C, T, H)
    norm = (None if scale is None else
            scale.permute(0, 2, 1, 3).reshape(B * C, 1, 1).to(seq.dtype))

    def unflat(x):
        return x.reshape(B, C, T, H).permute(0, 2, 1, 3)
    depths, raw_depths = [], []
    for _ in range(depth):
        fed = seq if norm is None else (
            seq * (norm / seq.norm(dim=-1, keepdim=True).clamp_min(1e-12)))
        if return_raw:
            raw = backbone.transformer.forecaster_forward(fed, on_sphere=False)
            raw_depths.append(unflat(raw))
            seq = backbone.transformer.sphere(raw)
        else:
            seq = backbone.transformer.forecaster_forward(fed)
        depths.append(unflat(seq))
    return (depths, raw_depths) if return_raw else depths


# ---------------------------------------------------------------------------
# The value-space objective (#415)
#
# `rollout_forecaster_latents` above composes the forecaster on its own LATENT
# output, and the loss then reads a cosine similarity. The functions below
# compose the SAME forecast in value space: the model decodes one patch of
# future values, those values re-enter the input head as the next patch, and
# the loss reads the actual values through a pinball term.
#
# They take the model unfrozen and keep the graph, so the whole body trains on
# them. That is the one difference from the head-training functions above,
# which run the backbone under `no_grad`.
# ---------------------------------------------------------------------------


def median_quantile_index(quantile_levels=QUANTILE_LEVELS):
    """Index of the level nearest 0.5 — the point forecast of a quantile head.

    The rollout feeds this one back as the next patch. A mean over the levels
    would be a different estimator at every asymmetric step.
    """
    levels = list(quantile_levels)
    return min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))


def patch_value_targets(x_norm, W=16, shift=0):
    """The actual values of patch ``t + 1 + shift``, for every position t.

    ``shift`` is the rollout depth: depth j reaches the patch j further out,
    so its target moves j patches with it.

    Args:
        x_norm: (B, T_raw, C) normalised input — the series the loss reads.
        W: patch size.
        shift: rollout depth j.

    Returns:
        targets: (B, T_valid, C, W)
        T_valid: positions whose target is inside the window,
            ``T - 1 - shift``.
    """
    B, T_raw, C = x_norm.shape
    T = T_raw // W
    T_valid = T - 1 - shift
    if T_valid <= 0:
        raise ValueError(
            f"shift={shift} leaves no supervised position: T={T} patches of "
            f"W={W} hold targets for t + 1 + shift < T.")
    patches = x_norm.view(B, T, W, C).permute(0, 1, 3, 2)      # (B, T, C, W)
    return patches[:, 1 + shift:1 + shift + T_valid], T_valid


def value_patches_to_series(v_hat, q_index):
    """Lay one quantile of a patch forecast back out as a value series.

    ``v_hat``: (B, T, C, Q, W) → (B, T * W, C), the shape the input head
    takes. This is what makes the rollout a VALUE-space rollout: the next
    forecast step reads the numbers the model just produced.
    """
    B, T, C, _, W = v_hat.shape
    median = v_hat[:, :, :, q_index, :]                        # (B, T, C, W)
    return median.permute(0, 1, 3, 2).reshape(B, T * W, C)


def value_space_forward(model, x_norm, freq_ids=None, freq_embs=None,
                        seasonality_ids=None, seasonality_embs=None,
                        patch_size=None):
    """One forecast step: normalised values in, the next patch's values out.

    Runs the cell unchanged — the input head (``prepare_encoder_input`` +
    patch encoder), the encoder stack and the forecaster — then decodes the
    forecaster latent through the model's value head.

    ``x_norm`` is ALREADY normalised, so the reversible normaliser runs once
    per step (in the caller) rather than once per rollout depth. Re-running
    it on a predicted series would rescale the forecast by its own statistics.

    ``patch_size`` picks the patch encoder and the value head of a
    multi-patch model (#417). None is the model's one size, W.

    Returns ``(f_lat, o_lat, v_hat)`` with ``f_lat``/``o_lat`` in the
    ``[B, T, C, H]`` layout the trainer's diagnostics read, and ``v_hat`` in
    ``[B, T, C, Q, P]``.
    """
    B, T_raw, C = x_norm.shape
    H = model.H
    P = model.W if patch_size is None else int(patch_size)
    T = T_raw // P
    xr = model.prepare_encoder_input(
        x_norm, freq_ids=freq_ids, freq_embs=freq_embs,
        seasonality_ids=seasonality_ids, seasonality_embs=seasonality_embs,
        patch_size=P)
    f_flat, o_flat = model.transformer(xr)
    f_lat = f_flat.reshape(B, C, T, H).permute(0, 2, 1, 3)
    o_lat = o_flat.reshape(B, C, T, H).permute(0, 2, 1, 3)
    # fp32 into the value head, so the pinball loss and the values the next
    # depth reads are fp32 whatever `--residual-dtype` the body runs at. That
    # is the trainer's own convention for everything downstream of a latent.
    return f_lat, o_lat, model.value_forward(f_lat.float(), patch_size=P)


def masked_quantile_loss(predicted, target, keep,
                         quantile_levels=QUANTILE_LEVELS):
    """:func:`quantile_loss` over the kept target values only (#419).

    ``keep`` has the shape of ``target``, ``(..., L)``. With every value kept
    this is :func:`quantile_loss`.
    """
    err = target.unsqueeze(-2) - predicted                   # (..., Q, L)
    q = predicted.new_tensor(list(quantile_levels)).view(
        *([1] * (predicted.dim() - 2)), -1, 1)
    loss = torch.maximum(q * err, (q - 1) * err)
    w = keep.unsqueeze(-2).to(loss.dtype)
    return (loss * w).sum() / (w.sum() * loss.shape[-2]).clamp(min=1.0)


def shift_pad(pad_mask, W, j):
    """The padded positions of the depth-j rolled input (#419).

    Depth j reads, at patch t, the forecast of patch t + j, so its padding
    is the input's padding moved j patches to the left.
    """
    out = torch.zeros_like(pad_mask)
    if j * W < pad_mask.shape[1]:
        out[:, :pad_mask.shape[1] - j * W] = pad_mask[:, j * W:]
    return out


def target_keep(pad_mask, target_mask):
    """``[B, T_raw, C]`` bool: the values a loss term may predict. A value
    counts when it is not left padding (#419) and lies after its window's
    split (#421). None when every value counts."""
    if pad_mask is None:
        return target_mask
    return ~pad_mask if target_mask is None else ~pad_mask & target_mask


def _depth_loss(v_hat, x_norm, W, j, keep, quantile_levels):
    """The pinball term of depth j, over the kept target values only when
    ``keep`` (:func:`target_keep`) marks them."""
    targets, t_valid = patch_value_targets(x_norm, W, shift=j)
    if keep is None:
        return quantile_loss(v_hat[:, :t_valid], targets, quantile_levels)
    kept, _ = patch_value_targets(keep, W, shift=j)
    return masked_quantile_loss(v_hat[:, :t_valid], targets, kept,
                                quantile_levels)


def value_space_objective(model, x_norm, *, depth=0, reduce="sum",
                          quantile_levels=QUANTILE_LEVELS,
                          freq_ids=None, freq_embs=None,
                          seasonality_ids=None, seasonality_embs=None,
                          patch_size=None, pad_mask=None, target_mask=None):
    """Pinball loss on the actual future values, rolled out in value space.

    Depth 0 predicts patch t + 1 from position t. Depth j re-runs the whole
    cell on the median forecast of depth j − 1 and is supervised against
    patch t + 1 + j — the same fixed-point approximation of the eval rollout
    that :func:`rollout_forecaster_latents` makes in latent space, one step
    of the forecast at a time. Gradient flows through the chain: the values
    fed back are not detached, so every depth trains the input head.

    ``reduce`` matches ``--train-rollout-reduce``: ``'sum'`` gives the
    forecast side ``depth + 1`` times its depth-0 weight, ``'mean'`` holds
    it. The two agree exactly at depth 0.

    ``patch_size`` is the size P every sample of the batch reads (#417),
    W by default. Each depth then advances the forecast by P values.

    Returns ``(loss, f_lat, o_lat, per_depth)``. ``f_lat`` / ``o_lat`` are
    depth 0's, the latents the trainer's diagnostics read. ``per_depth[j]``
    is the unweighted pinball loss of depth j.

    ``pad_mask`` (#419), ``[B, T_raw, C]``, marks left zero padding, as
    ``RevEWMNorm(skip_leading_zeros=True)`` leaves it after the norm call.
    A padded value is no target, and each rolled input keeps its padding at
    0, as the context of the eval rollout does. None: every value counts.

    ``target_mask`` (#421), ``[B, T_raw, C]``, marks the values after the
    split of each window (:func:`mean_std_inputs`). A loss term counts only
    when its predicted patch lies there, at every depth. None: every
    position trains, as before.
    """
    if reduce not in ("sum", "mean"):
        raise ValueError(f"reduce must be 'sum' or 'mean'; got {reduce!r}")
    q_index = median_quantile_index(quantile_levels)
    P = model.W if patch_size is None else int(patch_size)
    keep = target_keep(pad_mask, target_mask)
    x_in = x_norm
    f_lat0 = o_lat0 = None
    per_depth = []
    for j in range(depth + 1):
        f_lat, o_lat, v_hat = value_space_forward(
            model, x_in, freq_ids=freq_ids, freq_embs=freq_embs,
            seasonality_ids=seasonality_ids,
            seasonality_embs=seasonality_embs, patch_size=P)
        if j == 0:
            f_lat0, o_lat0 = f_lat, o_lat
        per_depth.append(_depth_loss(v_hat, x_norm, P, j, keep,
                                     quantile_levels))
        # CF_NAN_DEBUG (#421): the term, and the values the next depth
        # reads. A no-op when off.
        PROBE.note(f"loss P{P} depth {j}", per_depth[-1])
        if j < depth:
            x_in = value_patches_to_series(v_hat, q_index)
            if pad_mask is not None:
                x_in = x_in.masked_fill(shift_pad(pad_mask, P, j + 1), 0.0)
            PROBE.record(f"rollout feedback P{P} depth {j + 1}", x_in)
    loss = per_depth[0]
    for term in per_depth[1:]:
        loss = loss + term
    if reduce == "mean":
        loss = loss / len(per_depth)
    return loss, f_lat0, o_lat0, per_depth


def patch_size_groups(sample_sizes):
    """``{P: row indices}`` for a batch whose sample i reads size
    ``sample_sizes[i]``, in increasing P (#417)."""
    return {int(p): (sample_sizes == p).nonzero().squeeze(1)
            for p in sample_sizes.unique().tolist()}


def _rows(tensor, rows):
    """``tensor[rows]``, or None for an input the batch does not carry."""
    return None if tensor is None else tensor[rows.to(tensor.device)]


def _diagnostic_latents(latents, base_size):
    """``(f_lat, o_lat)`` of the base size's group, else of the largest."""
    size = (base_size if base_size in latents
            else max(latents, key=lambda s: latents[s][0]))
    return latents[size][1:]


def diagnostic_rows(sample_sizes, base_size):
    """``(size, rows)`` of the group whose latents the diagnostics read, by
    the rule of :func:`_diagnostic_latents`: the base size's group, else the
    largest, the smallest size first among equals."""
    sizes, counts = sample_sizes.unique(return_counts=True)
    size = (base_size if bool((sizes == base_size).any())
            else int(sizes[counts.argmax()]))
    return size, (sample_sizes == size).nonzero().squeeze(1)


def patch_rms_terms(pre_norm, patch_pad, n):
    """--patch-rms-weight (#421), for n rows: the mean over each row's real
    patches of (RMS(v) - 1)^2, with gradient, and the mean RMS, without.
    v is the vector a patch encoder feeds its LayerNorm (one per patch).
    ``patch_pad`` (``[n, T, C]``, True on a padded patch) leaves padding
    out. None counts every patch. One channel: ``pre_norm`` and ``patch_pad``
    hold the patches of a row in the same order."""
    rms = pre_norm.float().pow(2).mean(-1).sqrt().reshape(n, -1)
    if patch_pad is None:
        keep = torch.ones_like(rms)
    else:
        assert patch_pad.numel() == rms.numel(), "one channel only"
        keep = (~patch_pad).reshape(n, -1).to(rms.dtype)
    count = keep.sum(1).clamp(min=1.0)
    penalty = (((rms - 1.0) ** 2) * keep).sum(1) / count
    return penalty, (rms.detach() * keep).sum(1) / count


def multi_patch_value_objective(model, x_norm, sample_sizes, *, depth=0,
                                reduce="sum", quantile_levels=QUANTILE_LEVELS,
                                active=None, rms_weight=0.0, **conditioning):
    """:func:`value_space_objective` when each sample has its own patch size.

    The batch splits by patch size (#417). Each group runs the objective at
    its size P: its own patch encoder, its own value head, and a rollout
    that advances P values per depth. A group's loss is the mean over its
    samples, so a weight of (group size / batch size) makes the total the
    mean over all samples. The same weights combine ``per_depth``.

    ``sample_sizes`` is a LongTensor of one size per sample.
    ``conditioning`` takes the per-sample inputs of
    :func:`value_space_objective`: ``freq_*``, ``seasonality_*``, the
    ``pad_mask`` of #419 and the ``target_mask`` of #421, one row per sample.

    ``active`` (bool, one per sample, #421 --skip-nan-samples) counts only
    the active samples in the group weights. The trainer makes the other
    samples inert. None: every sample counts.

    ``rms_weight`` (#421 --patch-rms-weight) adds, per group, rms_weight
    times the mean over its active samples of patch_rms_terms on the depth-0
    patches: the vector each GRU patch encoder feeds its LayerNorm keeps an
    RMS near 1. ``model.last_patch_rms`` then holds the mean RMS.

    Returns ``(loss, f_lat, o_lat, per_depth)``. The trainer's diagnostics
    read one sequence length, so the latents are those of the base size
    W's group, or of the largest group when no sample reads W.
    """
    n = x_norm.shape[0] if active is None else int(active.sum())
    loss, per_depth, latents = 0.0, [0.0] * (depth + 1), {}
    rms_sum, rms_rows = 0.0, 0
    for size, rows in patch_size_groups(sample_sizes).items():
        part = {k: _rows(v, rows) for k, v in conditioning.items()}
        encoder = model.encoder.encoders[str(size)] if rms_weight else None
        if encoder is not None:
            encoder.pre_norm_sink = []
        try:
            g_loss, f_lat, o_lat, g_depths = value_space_objective(
                model, _rows(x_norm, rows), depth=depth, reduce=reduce,
                quantile_levels=quantile_levels, patch_size=size, **part)
            pre_norm = encoder.pre_norm_sink[0] if encoder is not None else None
        finally:
            if encoder is not None:
                encoder.pre_norm_sink = None
        if pre_norm is not None:
            pad = part.get("pad_mask")
            pad = None if pad is None else patch_padding(pad, size)
            penalty, row_rms = patch_rms_terms(pre_norm, pad, len(rows))
            on = (torch.ones_like(penalty) if active is None
                  else active[rows.to(active.device)].to(penalty.dtype))
            g_loss = g_loss + rms_weight * (penalty * on).sum() / on.sum().clamp(min=1.0)
            rms_sum += float((row_rms * on).sum())
            rms_rows += int(on.sum())
        PROBE.note(f"group P{size}", {"rows": rows, "loss": g_loss})
        share = (len(rows) if active is None
                 else int(active[rows.to(active.device)].sum())) / n
        loss = loss + share * g_loss
        per_depth = [a + share * b for a, b in zip(per_depth, g_depths)]
        latents[size] = (len(rows), f_lat, o_lat)
    f_lat, o_lat = _diagnostic_latents(latents, model.W)
    if rms_weight:
        model.last_patch_rms = rms_sum / max(rms_rows, 1)
    return loss, f_lat, o_lat, per_depth


# ---------------------------------------------------------------------------
# The mean/std scaling of Moirai 1.0 (#421): the split of a training window
#
# uni2ts `MaskedPrediction` (min_mask_ratio 0.15, max_mask_ratio 0.5 in
# moirai_{small,base,large}.yaml) draws r ~ U[0.15, 0.5] per sample. The
# last max(1, round(r * patches)) patches are the prediction range, and
# `PackedStdScaler` reads the observed values before it. The model here
# predicts the next patch at every position, so the split only decides
# which values the statistics read and which predictions the loss counts.
# ---------------------------------------------------------------------------

TARGET_RATIO_RANGE = (0.15, 0.5)


def draw_context_ends(real_lengths, sample_sizes, T_raw):
    """Where the context of each series window ends (#421).

    ``real_lengths`` (``[B, 1, C]``) counts the real values of each window,
    its length after the left padding. ``sample_sizes`` (``[B]``) is the
    patch size P of each sample. As uni2ts ``MaskedPrediction`` does, each
    sample draws one r ~ U[0.15, 0.5], and the last max(1, round(r n)) of
    the n whole patches of real values are the target. uni2ts crops a
    series to whole patches, so n does not count a first patch that holds
    padding too. That patch stays in the context. A window with fewer than
    two whole patches (length < 2 P) has no target: its context ends at
    ``T_raw``, and the loss counts none of its terms.

    Returns a CPU LongTensor ``[B, 1, C]``: the index of the first value
    after the context, a multiple of P. The draw uses torch's CPU generator.
    """
    lengths = real_lengths.detach().cpu().long()
    P = sample_sizes.detach().cpu().long().view(-1, 1, 1)
    low, high = TARGET_RATIO_RANGE
    ratio = low + (high - low) * torch.rand((lengths.shape[0], 1, 1),
                                            dtype=torch.float64)
    targets = torch.round(lengths // P * ratio).long().clamp(min=1)
    ends = (T_raw // P - targets) * P
    return torch.where(lengths < MIN_TIME_PATCHES * P, T_raw, ends)


def draw_short_context_ends(real_lengths, sample_sizes, T_raw):
    """Where the context of each series window ends, for the instance
    normalisation with no target leak (#482, #475).

    Each sample draws its context length c uniformly in 1 .. max(1, n // 2)
    whole patches, n the whole patches of its real values: a context of one
    patch to half of the window. As in :func:`draw_context_ends`, a first
    patch that holds padding too stays in the context, and a window with
    fewer than two whole patches has no target (its context ends at
    ``T_raw``). The draw makes the same call on torch's CPU generator as
    :func:`draw_context_ends`, so the other draws of a step do not move.

    Returns a CPU LongTensor ``[B, 1, C]``: the index of the first value
    after the context, a multiple of P.
    """
    lengths = real_lengths.detach().cpu().long()
    P = sample_sizes.detach().cpu().long().view(-1, 1, 1)
    u = torch.rand((lengths.shape[0], 1, 1), dtype=torch.float64)
    n = lengths // P
    context = 1 + (u * (n // 2).clamp(min=1)).long()
    ends = (T_raw // P - n + context) * P
    return torch.where(lengths < MIN_TIME_PATCHES * P, T_raw, ends)


def mean_std_inputs(model, x, freq_ids=None, multi_patch_sizes=(),
                    short_context=False):
    """``(x_norm, sample_sizes, target_mask)`` of one value-space step under
    the mean/std scaling (#421).

    1. Each sample draws its patch size from its frequency's range, among
       the sizes that cut its real values into two patches (uni2ts
       ``GetPatchSize``). A single-patch model reads W.
    2. Each window draws its split in patches of that size
       (:func:`draw_context_ends`).
    3. loc and scale come from the observed values before the split and
       normalise the whole window. No value after the split enters them.

    ``target_mask`` (``[B, T_raw, C]``) marks the values after the split.
    ``sample_sizes`` is None for a single-patch model. ``short_context``
    (#482) draws the split with :func:`draw_short_context_ends`.
    """
    B, T_raw, C = x.shape
    if model.rev_norm.skip_leading_zeros:
        lengths = T_raw - leading_zero_count(x).cpu()
    else:
        lengths = torch.full((B, 1, C), T_raw)
    sizes = torch.full((B,), model.W)
    if multi_patch_sizes:
        sizes = draw_patch_sizes(freq_ids, multi_patch_sizes, B,
                                 lengths=lengths.amax(dim=(1, 2)))
    draw = draw_short_context_ends if short_context else draw_context_ends
    ends = draw(lengths, sizes, T_raw).to(x.device)
    x_norm = model.rev_norm(x, mode='norm', context_end=ends)
    t = torch.arange(T_raw, device=x.device).view(1, -1, 1)
    return x_norm, (sizes if multi_patch_sizes else None), t >= ends


# ---------------------------------------------------------------------------
# The window filter of Moirai 2.0 (arXiv 2511.11698, Sec. 3): a sample is
# filtered out when its later segment deviates far from the segment its
# statistics came from. Here the measure is the max |z| of the target part,
# with z = (x - loc) / scale. A context value cannot pass sqrt(n) (at most
# 32 for 1,024 values), so a kept window feeds the model no value above
# max(32, z_max).
# ---------------------------------------------------------------------------

def window_max_z(x_norm, target_mask, pad_mask=None):
    """``[B]``: per window, the max |z| over the observed values of its
    target part. ``x_norm`` holds z there (#421). 0 for a window with no
    target, NaN for a window with a NaN in its target part."""
    real = target_mask if pad_mask is None else target_mask & ~pad_mask
    return x_norm.detach().abs().masked_fill(~real, 0.0).amax(dim=(1, 2))


def drop_far_windows(z_max, x_norm, target_mask, pad_mask, *per_sample):
    """Drop each window whose target part lies more than ``z_max`` scales
    from its context loc (#421).

    A dropped window leaves the batch: it adds no loss term, and none of its
    values reaches the model. ``per_sample`` holds the other per-sample
    inputs of the step (tensors or None), cut to the same rows. When no
    window is left, the batch stays whole but inert: zero inputs and no
    target, so the step trains on nothing.

    Returns ``((x_norm, target_mask, pad_mask, *per_sample), dropped share)``.
    """
    far = ~(window_max_z(x_norm, target_mask, pad_mask) <= z_max)
    tensors = (x_norm, target_mask, pad_mask, *per_sample)
    if bool(far.all()):
        inert = (torch.zeros_like(x_norm), torch.zeros_like(target_mask))
        return inert + tensors[2:], 1.0
    keep = ~far
    kept = tuple(None if t is None else t[keep.to(t.device)] for t in tensors)
    return kept, far.float().mean().item()


# ---------------------------------------------------------------------------
# The head bank (#412): one forecasting head per patch size
#
# A multi-patch backbone (#417) reads each series at its frequency's patch
# size. Its scoring head therefore has the structure of the value heads of
# the Moirai copy (#421f, `value_heads.<P>`): one head per size P, which
# decodes the Q quantiles of the P values of the next patch. The head of
# size P reads the forecaster latents of the backbone at size P.
# ---------------------------------------------------------------------------

class ForecastingHeadBank(nn.Module):
    """One forecasting head per patch size (#412).

    ``heads`` maps each size P to a quantile head whose ``forecast_len`` is
    P. Each head keeps its size as ``patch_size``, so :func:`forecast_B4`
    reads the context in patches of that size and decodes P values per
    rolled position. The state dict holds ``heads.<P>.*``.
    """

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleDict({str(p): heads[p] for p in sorted(heads)})
        for size, head in self.heads.items():
            if head.forecast_len != int(size):
                raise ValueError(f"head {size} decodes {head.forecast_len} "
                                 f"values, not {size}")
            head.patch_size = int(size)

    @property
    def sizes(self):
        return tuple(int(p) for p in self.heads)

    def head_for(self, size):
        """The head that decodes patches of ``size`` values."""
        return self.heads[str(int(size))]

    def for_frequency(self, backbone, freq):
        """The head of one eval config: its frequency's inference patch
        size (:mod:`src.patch_size`), or W for a single-size backbone."""
        sizes = getattr(backbone, "multi_patch_sizes", ())
        if not sizes:
            return self.head_for(backbone.W)
        (size,) = patch_size_choices(freq, sizes, training=False)
        return self.head_for(size)


def head_bank_sizes(state_dict):
    """The patch sizes of a head-bank checkpoint (#412), read off its keys
    ``heads.<P>.*``, or () for a checkpoint of one head."""
    found = [k.split(".")[1] for k in state_dict if k.startswith("heads.")]
    return tuple(sorted({int(p) for p in found if p.isdigit()}))


def bank_training_inputs(backbone, x, freq_ids, sizes):
    """``(x_norm, sample_sizes, keep)`` of one head-training step (#412).

    Each row draws its patch size from its frequency's training range and,
    under the mean/std scaling, its split, as the backbone trained
    (:func:`mean_std_inputs`): loc and scale read only the observed values
    before the split. ``keep`` (``[B, T_raw, C]``) marks the values a head
    is scored on: real values after the split. Before the split a target
    value is part of its own statistics, so it counts in no term. An EWMA
    backbone draws the sizes only and keeps every real value.
    """
    if isinstance(backbone.rev_norm, RevMeanStdNorm):
        x_norm, drawn, target = mean_std_inputs(backbone, x, freq_ids, sizes)
    else:
        x_norm = (backbone.rev_norm(x, mode='norm')
                  if backbone.rev_norm is not None else x)
        drawn = draw_patch_sizes(freq_ids, sizes, x.shape[0]) if sizes else None
        target = None
    if drawn is None:
        drawn = torch.full((x.shape[0],), backbone.W, dtype=torch.long)
    pad = getattr(backbone.rev_norm, "pad_mask", None)
    return x_norm, drawn, target_keep(pad, target)


def _bank_group_loss(backbone, head, x_norm, keep, size, labels,
                     layout="f_only"):
    """The pinball loss of the head of ``size`` on its rows: at each patch
    t, the quantiles of the P values of patch t + 1, over the kept targets.
    ``layout`` is the input of the head (:func:`forecast_head_input`)."""
    f_bc, _, e_bc = extract_forecaster_latents(
        backbone, x_norm, patch_size=size, normalised=True, with_encoder=True,
        **labels)
    seq, mask, start = forecast_head_input(backbone, x_norm, f_bc, layout,
                                           e_bc=e_bc, patch_size=size,
                                           normalised=True, **labels)
    targets, t_valid = compute_valid_targets(x_norm, W=size, forecast_len=size)
    preds = decode_forecast_head(head, seq, mask, start)[:, :t_valid]
    if keep is None:
        return quantile_loss(preds, targets)
    kept, _ = compute_valid_targets(keep.float(), W=size, forecast_len=size)
    return masked_quantile_loss(preds, targets, kept > 0.5)


# The latent of patch t that a reconstruction head reads (#425).
RECONSTRUCTION_LATENTS = ("encoder", "output")


def extract_reconstruction_latents(backbone, x, latent="encoder", **kwargs):
    """The latent of each patch that a reconstruction head reads (#425), and
    the normalised input.

    ``'encoder'`` is e[t], the encoder latent
    (:func:`extract_encoder_latents`): the target of the contrastive loss
    of a run of ours.

    ``'output'`` is f[t], the output of the whole transformer at patch t
    (:func:`extract_forecaster_latents`). A value-space backbone (#415, our
    copy of Moirai) has no loss on its encoder latent. Its value head reads
    this vector (:func:`value_space_forward`), so it is the one latent of
    that model.

    Each of the two reads patch t and the patches before it, and no later
    patch. So a head can decode the values of patch t from each one.
    ``kwargs`` go to the extract function: the labels, ``patch_size`` and
    ``normalised``.
    """
    if latent == "encoder":
        return extract_encoder_latents(backbone, x, **kwargs)
    if latent == "output":
        return extract_forecaster_latents(backbone, x, **kwargs)
    raise ValueError(f"Unknown latent {latent!r}. Use one of "
                     f"{RECONSTRUCTION_LATENTS}.")


def reconstruction_quantile_loss(preds, x_norm, W, keep=None, output_len=None):
    """The pinball loss of a reconstruction head (#425): at each patch t, the
    quantiles of the values of patch t itself, which its encoder latent e_t
    encodes. The prediction head of B4 reads patch t + 1 instead.

    ``preds`` is ``(B*C, T, Q, L)``, ``x_norm`` ``(B, T_raw, C)``. ``keep``
    (bool, the shape of ``x_norm``) marks the values a term may score: no
    padding (#419), and under the mean/std scaling only the values after the
    split (#421). None scores every value. ``output_len`` is L, W by default.
    """
    output_len = W if output_len is None else output_len
    targets, t_valid = compute_reconstruction_targets(
        x_norm, W=W, output_len=output_len, mode='encoder')
    preds = preds[:, :t_valid]
    if keep is None:
        return quantile_loss(preds, targets)
    kept, _ = compute_reconstruction_targets(
        keep.float(), W=W, output_len=output_len, mode='encoder')
    return masked_quantile_loss(preds, targets, kept > 0.5)


def _bank_group_reconstruction_loss(backbone, head, x_norm, keep, size,
                                    labels, latent="encoder"):
    """:func:`_bank_group_loss` of a reconstruction head (#425): the head of
    ``size`` reads the latents of its rows at that size, and decodes the
    values of each latent's own patch. ``latent`` names the latent
    (:func:`extract_reconstruction_latents`): the encoder latent by
    default."""
    e_bc, _ = extract_reconstruction_latents(
        backbone, x_norm, latent, patch_size=size, normalised=True, **labels)
    return reconstruction_quantile_loss(head(e_bc), x_norm, size, keep=keep)


def bank_quantile_loss(backbone, bank, x_norm, sample_sizes, keep=None,
                       freq_ids=None, seasonality_ids=None,
                       reconstruction=False, latent="encoder",
                       layout="f_only"):
    """The loss of a head bank on one batch (#412): each row trains the
    head of its patch size, on the frozen backbone's latents at that size.
    A group's loss counts with its share of the rows, as the backbone's
    groups do (#417).

    ``reconstruction`` (#425): each head decodes the encoder latent of a
    patch into the values of that patch, in place of the forecaster latent
    into the values of the next patch. ``latent`` names the latent that a
    reconstruction head reads (:func:`extract_reconstruction_latents`):
    ``'output'`` for a copy of Moirai. ``layout`` is the input of a
    forecast head (:func:`forecast_head_input`)."""
    loss = 0.0
    for size, rows in patch_size_groups(sample_sizes).items():
        labels = dict(freq_ids=_rows(freq_ids, rows),
                      seasonality_ids=_rows(seasonality_ids, rows))
        group = (backbone, bank.head_for(size), _rows(x_norm, rows),
                 _rows(keep, rows), size, labels)
        part = (_bank_group_reconstruction_loss(*group, latent)
                if reconstruction else _bank_group_loss(*group, layout))
        loss = loss + len(rows) / x_norm.shape[0] * part
    return loss


def _get_denorm_stats(backbone, C):
    """Extract last-timestep RevEWMNorm stats for denormalization."""
    if backbone.rev_norm is not None and backbone.rev_norm.mean is not None:
        last_mean = backbone.rev_norm.mean[:, -1:, :]  # (1, 1, C)
        last_stdev = backbone.rev_norm.stdev[:, -1:, :]
        mean_c = last_mean.squeeze(0).squeeze(0).unsqueeze(1)  # (C, 1)
        stdev_c = last_stdev.squeeze(0).squeeze(0).unsqueeze(1)
        return mean_c, stdev_c
    return None, None


def _denormalize(pred_norm, mean_c, stdev_c):
    """Denormalize predictions: pred_norm * stdev + mean."""
    if mean_c is not None:
        return pred_norm * stdev_c.clamp(min=1e-5) + mean_c
    return pred_norm


# ============================================================================
# Forecast strategies
# ============================================================================

def forecast_A1(backbone, head, x_context, horizon, device):
    """A1: Value-space rollout with 128-value head (original baseline).

    Identical to forecast_autoregressive — kept for API consistency.
    """
    return forecast_autoregressive(backbone, head, x_context, horizon, device)


def _last_forecast(head, f_bc):
    """The head's forecast at the last position.

    ``(C, L)`` for a point head, ``(C, Q, L)`` for a quantile head. A
    Gaussian head gives ``(mu, log_var)``, which becomes the same Q levels
    the B strategies read.
    """
    out = head(f_bc)
    if isinstance(out, tuple):
        out = head.to_quantiles(*out)
    return out[:, -1]


class ValueHeadForecaster(nn.Module):
    """The value head a value-space backbone trained with (#415), in the
    shape the A strategies read: from each forecaster latent, the Q
    quantiles of the next W values. Under :func:`forecast_A2` the model then
    forecasts on its own, autoregressively in value space, the way it
    trained. No separate head is trained.

    ``patch_size`` picks one size of a multi-patch backbone (#417): its
    value head decodes P values, and :func:`forecast_A2` reads the context
    in patches of P and steps by P. None keeps the backbone's one size W.
    """

    def __init__(self, backbone, quantile_levels=QUANTILE_LEVELS,
                 patch_size=None):
        super().__init__()
        if backbone.value_head_quantiles <= 0:
            raise ValueError("the backbone has no value head; train it with "
                             "--value-space-objective")
        self.patch_size = patch_size
        self.value_head = backbone.value_head_for(patch_size)
        self.num_quantiles = backbone.value_head_quantiles
        self.forecast_len = backbone.W if patch_size is None else int(patch_size)
        self.quantile_levels = list(quantile_levels)
        if len(self.quantile_levels) != self.num_quantiles:
            raise ValueError(f"{self.num_quantiles} quantiles in the value "
                             f"head, {len(self.quantile_levels)} levels given")

    def forward(self, f_lat):
        """``(..., H)`` latents to ``(..., Q, W)`` quantiles."""
        return self.value_head(f_lat).unflatten(
            -1, (self.num_quantiles, self.forecast_len))


def native_value_head(backbone, freq=None):
    """The backbone's own value head for one eval config (#415, #417).

    A multi-patch backbone reads the config at its frequency's inference
    patch size (:mod:`src.patch_size`). A single-patch backbone reads every
    config at W, as it did before #417.
    """
    if not getattr(backbone, "multi_patch_sizes", ()):
        return ValueHeadForecaster(backbone)
    (size,) = patch_size_choices(freq, backbone.multi_patch_sizes,
                                 training=False)
    return ValueHeadForecaster(backbone, patch_size=size)


def forecast_A2(backbone, head, x_context, horizon, device):
    """A2: Value-space rollout with W-value head.

    Same as A1 but head outputs W=16 values. Slides by W each step.

    A point head returns ``(horizon, C)``. A quantile or Gaussian head
    (#415) returns ``(num_quantiles, horizon, C)``, the shape
    :func:`forecast_B4` returns for one, and rolls its MEDIAN forward as the
    next patch.

    A head with a ``patch_size`` (the value head of a multi-patch backbone,
    #417) makes the backbone read the context in patches of that size, and
    the rollout then slides by that size.

    A backbone with the mean/std scaling (#421) takes loc and scale from the
    observed values of the full context, once. The rollout then feeds the
    normalised median back, as the training rollout does, so loc and scale
    stay fixed over the whole horizon, and every forecast is de-normalised
    with them.
    """
    forecast_len = head.forecast_len  # should be W (16)
    patch_size = getattr(head, "patch_size", None)
    fixed_scale = isinstance(backbone.rev_norm, RevMeanStdNorm)

    if x_context.dim() == 2:
        x_context = x_context.unsqueeze(0)
    x_context = x_context.to(device).float()
    B, T_ctx, C = x_context.shape

    all_preds = []
    remaining = horizon
    current_context = x_context.clone()
    if fixed_scale:
        # From here on the context is in normalised units (#421).
        with torch.no_grad():
            current_context = backbone.rev_norm(current_context, mode='norm')

    while remaining > 0:
        with torch.no_grad():
            f_bc, _ = extract_forecaster_latents(
                backbone, current_context, patch_size=patch_size,
                normalised=fixed_scale)
            pred_last = _last_forecast(head, f_bc)  # (C, L) or (C, Q, L)

            mean_c, stdev_c = _get_denorm_stats(backbone, C)
            if pred_last.dim() == 3:
                # The (C, 1) statistics broadcast over the Q levels.
                pred_actual = _denormalize(
                    pred_last,
                    None if mean_c is None else mean_c.unsqueeze(-1),
                    None if stdev_c is None else stdev_c.unsqueeze(-1))
                rolled = pred_actual[
                    :, median_quantile_index(head.quantile_levels), :]
            else:
                pred_actual = _denormalize(pred_last, mean_c, stdev_c)
                rolled = pred_actual

            n_take = min(forecast_len, remaining)
            all_preds.append(pred_actual[..., :n_take].cpu())
            remaining -= n_take

            if remaining > 0:
                if fixed_scale:
                    # #421: the normalised median rolls forward.
                    rolled = pred_last
                    if rolled.dim() == 3:
                        rolled = rolled[:, median_quantile_index(
                            head.quantile_levels)]
                new_values = rolled[:, :forecast_len].T.unsqueeze(0)
                current_context = torch.cat([
                    current_context[:, forecast_len:, :],
                    new_values
                ], dim=1)

    forecast = torch.cat(all_preds, dim=-1)
    if forecast.dim() == 3:
        return forecast.permute(1, 2, 0).numpy()  # (Q, horizon, C)
    return forecast.T.numpy()


def _b_variant_setup(backbone, x_context, device, patch_size=None):
    """Extract encoder latents and denorm stats for latent-space rollout.

    Returns e[0], ..., e[k] (encoder latents for context patches)
    and denormalization statistics. ``patch_size`` cuts the context into
    patches of that size (#412). None: the backbone's one size, W.
    """
    if x_context.dim() == 2:
        x_context = x_context.unsqueeze(0)
    x_context = x_context.to(device).float()
    B, T_ctx, C = x_context.shape

    with torch.no_grad():
        e_ctx, x_norm = extract_encoder_latents(
            backbone, x_context, patch_size=patch_size)  # (BC, n_ctx, H)
        mean_c, stdev_c = _get_denorm_stats(backbone, C)

    n_ctx = e_ctx.size(1)
    return e_ctx, mean_c, stdev_c, n_ctx, C


def rollout_steps(head, horizon, patch_values):
    """How many latents the B4 rollout makes for ``horizon`` values: one per
    patch of ``patch_values`` values. A block head (:mod:`src.block_head`)
    decodes ``head.latents_per_block`` = k consecutive latents at a time, so
    its count is a multiple of k: the last block is decoded whole, and the
    forecast is cut to the horizon. Every other head has k = 1."""
    k = getattr(head, "latents_per_block", 1)
    return math.ceil(horizon / (k * patch_values)) * k


def _b_variant_decode(head, e_ctx, rolled_f, n_ctx):
    """Feed [e[0], ..., e[k], f[k+1], ..., f[k+m]] to the head.

    The head is a content-based decoder (bidirectional GRU, no position
    encoding). It reconstructs the patch each latent represents:
    output at position i → values of p[i].

    A block head (:mod:`src.block_head`) decodes the rolled latents in
    blocks of k (``decode_from``): ``(BC, m / k, Q, P)``. The residual block
    decodes each rolled latent alone (``decode_from`` too).

    Args:
        head: ForecastingHead
        e_ctx: (BC, n_ctx, H) encoder latents e[0..k]
        rolled_f: (BC, m, H) rolled forecaster latents f[k+1..k+m]
        n_ctx: k+1, number of context patches

    Returns:
        rolled_out: (BC, m, forecast_len) head output at rolled positions
    """
    seq = torch.cat([e_ctx, rolled_f], dim=1)   # (BC, n_ctx+m, H)
    decode_from = getattr(head, "decode_from", None)
    if decode_from is not None:
        return decode_from(seq, n_ctx)
    all_out = head(seq)
    # Gaussian heads return (mu, log_var). Convert to quantile shape so
    # downstream forecast_* code can treat them like quantile heads.
    if isinstance(all_out, tuple):
        mu, log_var = all_out
        all_out = head.to_quantiles(mu, log_var)  # (BC, n_ctx+m, Q, L)
    return all_out[:, n_ctx:, ...]               # (BC, m, ...)


def forecast_B1(backbone, head, x_context, horizon, device):
    """B1: Latent rollout, per-token decode, last chunk uses full output_len.

    Sequence: [e[0], ..., e[k], f[k+1], ..., f[k+m]]
    Forecast: W values per rolled position, except the last position
              uses up to output_len values to cover remaining horizon.
    """
    W_bb = backbone.W
    output_len = head.forecast_len

    e_ctx, mean_c, stdev_c, n_ctx, C = _b_variant_setup(
        backbone, x_context, device)

    with torch.no_grad():
        n_tokens = math.ceil(horizon / W_bb)                        # m
        rolled_f = rollout_latent(backbone, e_ctx, n_tokens)        # (BC, m, H)
        rolled_out = _b_variant_decode(head, e_ctx, rolled_f, n_ctx)  # (BC, m, output_len)

        preds = []
        remaining = horizon
        for i in range(rolled_out.size(1)):
            pred_norm = rolled_out[:, i, :]                         # (BC, output_len)
            if remaining <= output_len:
                n_take = remaining   # last chunk: use full capacity
            else:
                n_take = W_bb
            preds.append(_denormalize(pred_norm[:, :n_take], mean_c, stdev_c).cpu())
            remaining -= n_take
            if remaining <= 0:
                break

    return torch.cat(preds, dim=1).T.numpy()


def forecast_B2(backbone, head, x_context, horizon, device):
    """B2: Latent rollout, per-token decode, crop each to W.

    Sequence: [e[0], ..., e[k], f[k+1], ..., f[k+m]]
    Like B4 but uses a head with output_len=128, cropped to W per position.
    """
    W_bb = backbone.W

    e_ctx, mean_c, stdev_c, n_ctx, C = _b_variant_setup(
        backbone, x_context, device)

    with torch.no_grad():
        n_tokens = math.ceil(horizon / W_bb)                        # m
        rolled_f = rollout_latent(backbone, e_ctx, n_tokens)        # (BC, m, H)
        rolled_out = _b_variant_decode(head, e_ctx, rolled_f, n_ctx)  # (BC, m, output_len)

        preds = []
        remaining = horizon
        for i in range(rolled_out.size(1)):
            pred_norm = rolled_out[:, i, :]                         # (BC, output_len)
            n_take = min(W_bb, remaining)
            preds.append(_denormalize(pred_norm[:, :n_take], mean_c, stdev_c).cpu())
            remaining -= n_take
            if remaining <= 0:
                break

    return torch.cat(preds, dim=1).T.numpy()


def forecast_B3(backbone, head, x_context, horizon, device, recon_mode=None):
    """B3/B3R: Latent rollout, non-overlapping block decode.

    Sequence: [e[0], ..., e[k], f[k+1], ..., f[k+m]]
    Take FIRST position in each group of (output_len/W) tokens.
    Position 0 → p[k+1..k+output_len/W], position stride → next block, and so on.
    """
    W_bb = backbone.W
    output_len = head.forecast_len
    stride = output_len // W_bb                                     # 8 for output_len=128

    e_ctx, mean_c, stdev_c, n_ctx, C = _b_variant_setup(
        backbone, x_context, device)

    with torch.no_grad():
        n_blocks = math.ceil(horizon / output_len)
        n_tokens = n_blocks * stride                                # m
        rolled_f = rollout_latent(backbone, e_ctx, n_tokens)        # (BC, m, H)
        rolled_out = _b_variant_decode(head, e_ctx, rolled_f, n_ctx)  # (BC, m, output_len)

        preds = []
        remaining = horizon
        for block_start in range(0, rolled_out.size(1), stride):
            if remaining <= 0:
                break
            pred_norm = rolled_out[:, block_start, :]               # (BC, output_len)
            n_take = min(output_len, remaining)
            preds.append(_denormalize(pred_norm[:, :n_take], mean_c, stdev_c).cpu())
            remaining -= n_take

    return torch.cat(preds, dim=1).T.numpy()


def forecast_B4(backbone, head, x_context, horizon, device):
    """B4: Latent rollout, per-token decode with W-value head.

    Sequence: [e[0], ..., e[k], f[k+1], ..., f[k+m]]
    W values from each rolled position. Simplest latent rollout strategy.

    For an MSE head, returns ``(horizon, C)``.
    For a QuantileForecastingHead, returns ``(num_quantiles, horizon, C)``
    so the eval predictor can build a real probabilistic forecast.

    A head with a ``patch_size`` (one head of a :class:`ForecastingHeadBank`,
    #412) makes the backbone read the context in patches of that size, and
    each rolled position then decodes that many values. The forecast is
    unscaled with the context's statistics: for the mean/std scaling (#421),
    the loc and the scale of the whole context.

    The head of one block size P of a block head (:mod:`src.block_head`)
    decodes each block of k = P / W rolled latents into P values. The rollout
    makes whole blocks (:func:`rollout_steps`), and the forecast is cut to
    the horizon.
    """
    patch_size = getattr(head, "patch_size", None)
    W_bb = patch_size or backbone.W

    e_ctx, mean_c, stdev_c, n_ctx, C = _b_variant_setup(
        backbone, x_context, device, patch_size=patch_size)

    is_quantile = isinstance(
        head, (QuantileForecastingHead, LinearQuantileForecastingHead,
               ResidualBlockQuantileHead, TransformerQuantileForecastingHead,
               TransformerGaussianForecastingHead))

    with torch.no_grad():
        n_tokens = rollout_steps(head, horizon, W_bb)               # m
        rolled_f = rollout_latent(backbone, e_ctx, n_tokens)        # (BC, m, H)
        rolled_out = _b_variant_decode(head, e_ctx, rolled_f, n_ctx)
        # MSE head     : rolled_out = (BC, m, L)
        # Quantile head: rolled_out = (BC, m, Q, L)
        # Block head   : rolled_out = (BC, m / k, Q, P)

        preds = []
        remaining = horizon
        for i in range(rolled_out.size(1)):
            pred_norm = rolled_out[:, i, ...]                       # (BC, L) or (BC, Q, L)
            n_take = min(head.forecast_len, remaining)
            if is_quantile:
                pred_norm = pred_norm[..., :n_take]                 # (BC, Q, n_take)
                # Denormalize per-quantile (broadcasting over Q):
                # mean_c, stdev_c are (BC, 1) — reshape to (BC, 1, 1) for Q-broadcast.
                m = mean_c.unsqueeze(-1)
                s = stdev_c.unsqueeze(-1).clamp(min=1e-5)
                pred_actual = pred_norm * s + m                     # (BC, Q, n_take)
                preds.append(pred_actual.cpu())
            else:
                pred_norm = pred_norm[:, :n_take]
                preds.append(_denormalize(pred_norm, mean_c, stdev_c).cpu())
            remaining -= n_take
            if remaining <= 0:
                break

    if is_quantile:
        out = torch.cat(preds, dim=-1)                              # (BC, Q, horizon)
        # (BC, Q, horizon) → (Q, horizon, C). BC = B*C, B=1 in eval.
        Q = out.size(1)
        BC = out.size(0)
        # Predictor calls eval with B=1 in our gluonts wrapper, so BC == C.
        return out.permute(1, 2, 0).numpy()                         # (Q, horizon, C)
    return torch.cat(preds, dim=1).T.numpy()                        # (horizon, C)


def windows_per_pass(batch_size, n_ctx, n_horizon):
    """How many windows of one config a batched B4 pass holds
    (``--forecast-batch-size``): ``batch_size``, or fewer when the horizon
    has more patches than the context. ``n_ctx`` and ``n_horizon`` count the
    patches of the context and of the horizon. The rollout of a window holds
    its context latents and its horizon latents. So a pass never holds more
    latents than ``batch_size`` windows with a horizon as long as the
    context, down to one window per pass."""
    return max(1, min(batch_size,
                      2 * batch_size * n_ctx // (n_ctx + n_horizon)))


def forecast_B4_windows(backbone, head, contexts, horizon, device):
    """:func:`forecast_B4` of ``B`` windows in one pass.

    ``contexts`` is ``(B, T_ctx, C)``: windows of one context length and one
    horizon, as the windows of one GIFT-Eval config. The normaliser, the
    rollout scale (:func:`context_latent_norm`), the left padding (#419) and
    the unscaling are per window. So each window gets the forecast that
    :func:`forecast_B4` gives it alone, up to floating-point noise.

    Returns ``(B, num_quantiles, horizon, C)`` for a quantile head and
    ``(B, horizon, C)`` for a point head, as :func:`reconstruct_windows`.
    """
    patch_size = getattr(head, "patch_size", None)
    W_bb = patch_size or backbone.W
    contexts = torch.as_tensor(contexts, dtype=torch.float32).to(device)
    B, _, C = contexts.shape
    with torch.no_grad():
        e_ctx, _ = extract_encoder_latents(backbone, contexts,
                                           patch_size=patch_size)
        rolled_f = rollout_latent(backbone, e_ctx,
                                  rollout_steps(head, horizon, W_bb))
        out = _b_variant_decode(head, e_ctx, rolled_f, e_ctx.size(1))
        # (BC, m, [Q,] L): the L values of each rolled position, in order,
        # cut to the horizon. A block head gives (BC, m / k, Q, P): the P
        # values of each block, in order.
        values = out.movedim(1, -2).reshape(B, C, *out.shape[2:-1], -1)
        values = values[..., :horizon]                   # (B, C, [Q,] horizon)
        if backbone.rev_norm is not None and backbone.rev_norm.mean is not None:
            # The statistics at the last context value of each window.
            shape = (B, C) + (1,) * (values.dim() - 2)
            mean = backbone.rev_norm.mean[:, -1, :].reshape(shape)
            stdev = backbone.rev_norm.stdev[:, -1, :].reshape(shape)
            values = values * stdev.clamp(min=1e-5) + mean
    if values.dim() == 4:
        return values.permute(0, 2, 3, 1).cpu().numpy()  # (B, Q, horizon, C)
    return values.permute(0, 2, 1).cpu().numpy()         # (B, horizon, C)


def forecast_B3R(backbone, head, x_context, horizon, device):
    """B3R: Same as B3, kept for backward compatibility."""
    return forecast_B3(backbone, head, x_context, horizon, device)


# ============================================================================
# R (#425): the reconstruction of the true horizon. Not a forecast.
# ============================================================================

def normalise_window(backbone, window, context_end):
    """``window`` (``(B, T_raw, C)``) normalised as the backbone reads it, with
    the statistics of the B4 forecast of its first ``context_end`` values.

    The mean/std scaling (#421) takes loc and scale from the context only and
    applies them to the whole window. The EWMA is causal, so its statistics
    at a context value read no later value.
    """
    if backbone.rev_norm is None:
        return window
    if isinstance(backbone.rev_norm, RevMeanStdNorm):
        end = torch.full((window.shape[0], 1, window.shape[2]), context_end,
                         device=window.device)
        return backbone.rev_norm(window, mode='norm', context_end=end)
    return backbone.rev_norm(window, mode='norm')


def reconstruct_windows(backbone, head, contexts, horizons, device,
                        latent="encoder"):
    """R (#425): the encoder reads each context AND its true horizon, and the
    reconstruction head decodes the latents of the horizon patches.

    The model sees the future here, so the result measures how much of each
    patch the encoder latent keeps, not a forecast. Each window is a context
    of the B4 forecast, then its horizon, then copies of the last value up
    to a whole patch of the head's size P. Each position is unscaled with
    the statistics it was normalised with. The windows of one batch share
    one context length and one horizon length, as the windows of one GIFT-Eval
    config do.

    Args:
        backbone: frozen ConfigurableModel.
        head: a reconstruction head that decodes P values per position. A
            head of a :class:`ForecastingHeadBank` carries its ``patch_size``.
        contexts: ``(B, T_ctx, C)``, as B4 takes one context.
        horizons: ``(B, h, C)`` true values, with no NaN.
        device: torch device.
        latent: the latent that the head reads
            (:func:`extract_reconstruction_latents`): the encoder latent by
            default, ``'output'`` for the head of a copy of Moirai.

    Returns:
        ``(B, num_quantiles, h, C)`` for a quantile head, ``(B, h, C)`` for
        a point head.
    """
    size = getattr(head, "patch_size", None) or backbone.W
    if head.forecast_len != size:
        raise ValueError(f"a reconstruction head of patch size {size} decodes "
                         f"{size} values. This one decodes "
                         f"{head.forecast_len} values.")
    contexts = torch.as_tensor(contexts, dtype=torch.float32).to(device)
    future = torch.as_tensor(horizons, dtype=torch.float32).to(device)
    B, n_ctx, C = contexts.shape
    h = future.shape[1]
    tail = future[:, -1:].expand(-1, (-(n_ctx + h)) % size, -1)
    window = torch.cat([contexts, future, tail], dim=1)
    with torch.no_grad():
        x_norm = normalise_window(backbone, window, n_ctx)
        e_bc, _ = extract_reconstruction_latents(
            backbone, x_norm, latent, patch_size=size, normalised=True)
        out = head(e_bc)
        if isinstance(out, tuple):
            out = head.to_quantiles(*out)                   # (BC, T, Q, P)
        T = out.shape[1]
        values = out.movedim(1, -2).reshape(B, C, *out.shape[2:-1], T * size)
        values = values[..., n_ctx:n_ctx + h]               # (B, C, [Q,] h)
        if backbone.rev_norm is not None:
            mean, stdev = (s.expand(*window.shape)[:, n_ctx:n_ctx + h]
                           .permute(0, 2, 1)                # (B, C, h)
                           for s in (backbone.rev_norm.mean,
                                     backbone.rev_norm.stdev))
            if values.dim() == 4:
                mean, stdev = mean.unsqueeze(2), stdev.unsqueeze(2)
            values = values * stdev.clamp(min=1e-5) + mean
    if values.dim() == 4:
        return values.permute(0, 2, 3, 1).cpu().numpy()    # (B, Q, h, C)
    return values.permute(0, 2, 1).cpu().numpy()           # (B, h, C)


class ZeroReconstructionHead(nn.Module):
    """The floor of strategy R (#425): a head with no weights that gives the
    normalised value 0 for each quantile of each value.

    Unscaled, each value is then the mean that normalised it: under the
    EWMA, the EWMA at that value, which reads the true horizon up to it.
    Under the mean/std scaling, the loc of the context. The score of this
    head is the part of an R score that the statistics give with no
    encoder.
    """

    def __init__(self, patch_size, quantile_levels=QUANTILE_LEVELS):
        super().__init__()
        self.patch_size = self.forecast_len = patch_size
        self.quantile_levels = list(quantile_levels)

    def forward(self, latents, src_mask=None):
        """``(B*C, T, H)`` latents to ``(B*C, T, Q, P)`` zeros."""
        n, t = latents.shape[:2]
        return latents.new_zeros(n, t, len(self.quantile_levels),
                                 self.forecast_len)


def reconstruct_horizon(backbone, head, x_context, horizon, device,
                        latent="encoder"):
    """:func:`reconstruct_windows` of one window.

    ``x_context`` is ``(T_ctx, C)`` or ``(1, T_ctx, C)``, and ``horizon``
    ``(h,)`` or ``(h, C)``. Returns ``(num_quantiles, h, C)`` for a quantile
    head and ``(h, C)`` for a point head, as :func:`forecast_B4` returns.
    """
    x_context = torch.as_tensor(x_context, dtype=torch.float32)
    if x_context.dim() == 2:
        x_context = x_context.unsqueeze(0)
    future = torch.as_tensor(np.asarray(horizon), dtype=torch.float32)
    future = future.unsqueeze(-1) if future.dim() == 1 else future
    return reconstruct_windows(backbone, head, x_context, future[None],
                               device, latent=latent)[0]


# Strategy dispatch
FORECAST_STRATEGIES = {
    'A1': forecast_A1,
    'A2': forecast_A2,
    'B1': forecast_B1,
    'B2': forecast_B2,
    'B3': forecast_B3,
    'B3R': forecast_B3R,
    'B4': forecast_B4,
}


def forecast_with_strategy(strategy, backbone, head, x_context, horizon, device):
    """Dispatch to the appropriate forecast strategy.

    Args:
        strategy: one of 'A1', 'A2', 'B1', 'B2', 'B3', 'B3R', 'B4'
        backbone, head, x_context, horizon, device: same as forecast_autoregressive
    """
    fn = FORECAST_STRATEGIES.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {list(FORECAST_STRATEGIES)}")
    return fn(backbone, head, x_context, horizon, device)
