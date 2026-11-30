#!/usr/bin/env python3
"""
Training script for the forecasting head on top of a frozen contrastive backbone.

Trains a GRU-based ForecastingHead to decode backbone forecaster latents
into future normalized values. The backbone is kept frozen; only the head
is trained.

Usage:
    # Train from scratch
    python scripts/train_forecasting_head.py \
        --backbone-path checkpoints/tiny_best_gap.pth \
        --device cuda:1

    # Resume from checkpoint
    python scripts/train_forecasting_head.py \
        --backbone-path checkpoints/tiny_best_gap.pth \
        --device cuda:1 \
        --resume checkpoints/forecast_head_best.pth
"""

import argparse
import collections
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.optim as optim

from src.models import ConfigurableModel, count_parameters
from src.checkpoint import (depthwise_conv_of, encoder_type_of,
                            gru_input_bound_of, multi_patch_sizes_of,
                            prepare_backbone_state_dict,
                            reconstruction_latent_of, save_atomic,
                            save_encoder_source)
from src.dataloader import create_hf_dataloader, create_mixed_periodic_dataloader
from src.freq_embedding import vocab_of_rows
from src.loss import masked_mean
from src.forecasting_head import (
    ForecastingHead,
    QuantileForecastingHead,
    LinearForecastingHead,
    LinearQuantileForecastingHead,
    BLOCK_NORMS, ResidualBlockQuantileHead,
    TransformerQuantileForecastingHead,
    TransformerGaussianForecastingHead,
    ForecastingHeadBank,
    bank_quantile_loss,
    bank_training_inputs,
    decode_forecast_head,
    forecast_head_input,
    HEAD_TRAIN_INPUTS,
    QUANTILE_LEVELS,
    quantile_loss,
    gaussian_nll_loss,
    W,
    FORECAST_LEN,
    extract_forecaster_latents,
    extract_encoder_latents,
    extract_reconstruction_latents,
    rollout_latent,
    compute_valid_targets,
    masked_quantile_loss,
    valid_target_keep,
    compute_reconstruction_targets,
    reconstruction_quantile_loss,
)
from src.freq_family import (FAMILY_BODIES, FAMILY_MEMBERS, FAMILY_RULES,
                             FrequencyFamilyHead, check_family_members,
                             family_row_members)
from src.block_head import (BLOCK_SIZES, TRUNK_MODES, BlockSizeHead,
                            block_head_loss, check_block_sizes,
                            row_block_sizes)
from src.latent_head import (bank_groups, forecaster_groups,
                             copy_mean, copy_weights, latent_copy_loss,
                             latent_head_losses, row_draws, set_pass_dtype)


def lr_multiplier(step: int, total_steps: int, schedule: str,
                  warmup_steps: int, decay_start_step: int,
                  final_lr_ratio: float) -> float:
    """Multiplier in [0, 1] applied to peak LR at training step ``step``.

    Schedules:
      ``constant``: 1.0 always (existing behaviour).
      ``wsd``:     warmup (linear 0→1) → stable at 1 → linear decay 1→
                   final_lr_ratio over [decay_start_step, total_steps].
      ``cosine``:  warmup → cosine from 1 → final_lr_ratio over
                   [warmup_steps, total_steps]. ``decay_start_step`` ignored.
    """
    if step < warmup_steps:
        return step / max(warmup_steps, 1)
    if schedule == "constant":
        return 1.0
    if schedule == "wsd":
        if step < decay_start_step:
            return 1.0
        if step >= total_steps:
            return final_lr_ratio
        prog = (step - decay_start_step) / max(total_steps - decay_start_step, 1)
        return 1.0 - prog * (1.0 - final_lr_ratio)
    if schedule == "cosine":
        if step >= total_steps:
            return final_lr_ratio
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return final_lr_ratio + 0.5 * (1.0 - final_lr_ratio) * (
            1.0 + math.cos(math.pi * prog))
    raise ValueError(f"unknown schedule '{schedule}'")

# -- Backbone architecture (must match checkpoint) ---------------------------
BACKBONE_CONFIG = dict(
    C=4, H=512, W=16,
    encoder_type="gru", num_layers=6, nhead=8,
    ffn_mult=4.0, activation="gelu", depthwise_conv=3, dropout=0.1,
)

# -- Head architecture -------------------------------------------------------
HEAD_CONFIG = dict(
    H=512, hidden_dim=128, num_gru_layers=2, forecast_len=FORECAST_LEN, dropout=0.1,
)

T_RAW = 1024


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train forecasting head on frozen contrastive backbone")
    p.add_argument("--backbone-path", required=True,
                   help="Path to trained backbone checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--total-steps", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-dir", default="checkpoints",
                   help="Directory for all checkpoints")
    p.add_argument("--run-name", default="forecast_head",
                   help="Run name prefix for checkpoint files")
    p.add_argument("--resume", default=None,
                   help="Path to forecasting head checkpoint to resume from")
    p.add_argument("--log-every", type=int, default=500,
                   help="Log metrics every N steps")
    p.add_argument("--save-every", type=int, default=5000,
                   help="Save snapshot every N steps (never overwritten)")
    p.add_argument("--hf-repo",
                   default="jeremycochoy/contrastive-training-tiny-bundles",
                   help="HuggingFace dataset repo ID for streaming")
    p.add_argument("--hf-path", default="tiny_mixed_v1",
                   help="Subdirectory within the HF repo")
    p.add_argument("--skip-rows", type=int, default=0,
                   help="HF rows to skip (for data position resume)")
    # #419: a backbone trained on GiftEvalPretrain (its checkpoint holds
    # rev_norm.leading_zero_pad) trains its head on the same stream, with no
    # flag. These two only point that stream elsewhere (tests).
    p.add_argument("--gift-pretrain-index", default=None,
                   help="GiftEvalPretrain record-batch index. Default: "
                        "src/gift_pretrain_index.json.gz.")
    p.add_argument("--gift-pretrain-root", default=None,
                   help="A local copy of the dataset repository to read "
                        "instead of Hugging Face (tests).")
    p.add_argument("--no-resume-data-skip", action="store_true",
                   help="When resuming, DON'T compute skip_rows from start_step. "
                        "The HF skip is O(rows_to_skip) and can take an hour+ "
                        "for multi-M skips. Since our corpus is much larger than "
                        "what we train on, re-seeing some early rows is harmless.")
    p.add_argument("--quantile-head", action="store_true",
                   help="Use QuantileForecastingHead with pinball loss "
                        "(9 quantile levels) instead of the MSE point head. "
                        "Replaces all final-layer projections; rest of the GRU "
                        "trunk identical. Required by GIFT-Eval's WQL metric.")
    p.add_argument("--rev-norm-kind", default="ewma",
                   choices=["ewma", "revin", "meanstd", "none"],
                   help="MUST match the backbone's training-time choice "
                        "(both RevEWMNorm and RevIN have 0 params so state_dict "
                        "doesn't disambiguate). Default 'ewma'. A checkpoint "
                        "with the mean/std scaling (#421) names it with the "
                        "buffer rev_norm.mean_std_scaling, and the head reads "
                        "that kind whatever this flag says.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--grad-clip", type=float, default=1.0,
                   help="Max gradient norm for clipping (0 to disable)")
    p.add_argument("--forecast-len", type=int, default=128,
                   help="Head forecast length: 128 (default) or 16 for "
                        "W-heads. A head bank (#412) does not read it: its "
                        "head of patch size P decodes P values.")
    p.add_argument("--mixed-rollout", type=int, default=0,
                   help="If >0, train on mixed real+rolled latent sequences. "
                        "Uses first 48 patches as context, rolls out N tokens, "
                        "and trains on the full [context+rolled] sequence.")
    p.add_argument("--reconstruction", default=None,
                   choices=["forecaster", "encoder"],
                   help="Train as RECONSTRUCTION head (time-aligned targets). "
                        "'forecaster': f[t]→patch t+1 values. "
                        "'encoder': e[t]→patch t values. On a checkpoint "
                        "with a value head (#415, a copy of Moirai), the "
                        "latent of patch t is the output of the whole "
                        "transformer, f[t]: the vector that its value head "
                        "reads (#425). "
                        "If not set, uses old prediction targets (head predicts future).")
    p.add_argument("--encoder-type", default=None,
                   choices=["mlp", "mlp_wide", "residual_silu", "gru", "conv"],
                   help="Override backbone encoder type (must match checkpoint)")
    p.add_argument("--encoder-source", default="student",
                   choices=["student", "teacher"],
                   help="Which encoder the head reads (#393). 'student' "
                        "(default) is every run before #393. 'teacher' loads "
                        "the backbone with the EMA teacher's patch embedding "
                        "and encoder stack in place of the student's, so the "
                        "head decodes teacher latents; the forecaster stays "
                        "the student's (the teacher has none). Requires a "
                        "backbone trained with --ema-embedding / "
                        "--ema-encoder. The choice is written next to every "
                        "head checkpoint and the official eval refuses to "
                        "run a head on the other encoder.")
    p.add_argument("--freq-emb-dim", type=int, default=None,
                   help="Frequency embedding dim in the backbone. If the "
                        "backbone was trained with freq_emb_dim=D, set the same "
                        "here so the state_dict loads. Auto-detected from the "
                        "checkpoint if omitted.")
    p.add_argument("--seasonality-emb-dim", type=int, default=None,
                   help="Seasonality embedding dim in the backbone. "
                        "Auto-detected from the checkpoint if omitted.")
    p.add_argument("--rev-norm-span", type=int, default=32,
                   help="Span used by the backbone's RevEWMNorm. MUST match "
                        "the backbone's training-time value (norm has 0 params "
                        "so state_dict doesn't disambiguate). Default 32.")
    p.add_argument("--patch-stats", default="auto",
                   choices=["auto", "none", "diff", "raw"],
                   help="Backbone patch-stats setting. 'auto' (default) "
                        "detects from the encoder's input width in the "
                        "checkpoint; pass an explicit value to override.")
    p.add_argument("--mix-ratio", type=float, default=0.0,
                   help="If >0, train on a mix of HF + on-the-fly periodic "
                        "synth (matches the backbone's MixedPeriodicLoader). "
                        "1.0 = synth-only — used for the synth-only "
                        "2026-04-17_reconstruction-head experiment.")
    p.add_argument("--synth-seed", type=int, default=None,
                   help="Seed for the periodic synth generator when "
                        "--mix-ratio > 0. Defaults to args.seed + 20_000 to "
                        "stay separate from the backbone's synth stream.")
    # Backbone architecture overrides — match the values used when training
    # the backbone (see experiments/freq-embedding/scripts/train.py CLI).
    # If omitted, the historical defaults (C=4, H=512, nhead=8, num_layers=6,
    # T_RAW=1024) are used and the state_dict load will fail with a size
    # mismatch on a non-default backbone.
    p.add_argument("--t-raw", type=int, default=None,
                   help="Backbone context window. Overrides T_RAW (default 1024).")
    p.add_argument("--n-channels", type=int, default=None,
                   help="Backbone input channel count C. Overrides "
                        "BACKBONE_CONFIG['C'] (default 4).")
    p.add_argument("--d-model", type=int, default=None,
                   help="Backbone hidden width H. Overrides "
                        "BACKBONE_CONFIG['H'] (default 512).")
    p.add_argument("--n-heads", type=int, default=None,
                   help="Backbone transformer heads. Overrides "
                        "BACKBONE_CONFIG['nhead'] (default 8).")
    p.add_argument("--num-layers", type=int, default=None,
                   help="Backbone transformer depth. Overrides "
                        "BACKBONE_CONFIG['num_layers'] (default 6).")
    p.add_argument("--forecaster-d-model", type=int, default=None,
                   help="Backbone forecaster bottleneck dim. None=same as d-model. "
                        "Required to match v13 backbone (default 128).")
    p.add_argument("--forecaster-n-heads", type=int, default=None,
                   help="Backbone forecaster heads. None=same as n-heads. "
                        "v13 uses 4.")
    # -- LR schedule + AdamW HP --------------------------------------------
    p.add_argument("--schedule", default="constant",
                   choices=["constant", "wsd", "cosine"],
                   help="LR schedule. 'wsd': warmup→stable→linear decay "
                        "(MiniCPM/Hägele et al). 'cosine': warmup→cosine. "
                        "Default 'constant' (the legacy baseline).")
    p.add_argument("--warmup-steps", type=int, default=0,
                   help="Linear warmup from 0→peak LR over this many steps.")
    p.add_argument("--decay-start-step", type=int, default=None,
                   help="WSD only: step at which the linear cooldown begins. "
                        "Defaults to 0.8 * total_steps. Ignored for cosine.")
    p.add_argument("--final-lr-ratio", type=float, default=0.1,
                   help="Cooldown / cosine endpoint as a fraction of peak LR.")
    p.add_argument("--beta1", type=float, default=0.9,
                   help="AdamW β1.")
    p.add_argument("--beta2", type=float, default=0.999,
                   help="AdamW β2. Set 0.98 to match Moirai HP.")
    p.add_argument("--weight-decay", type=float, default=0.01,
                   help="AdamW weight decay. Set 0.1 to match Moirai HP.")
    p.add_argument("--eps", type=float, default=1e-8,
                   help="AdamW eps.")
    # -- Head architecture --------------------------------------------------
    p.add_argument("--head-arch", default="gru",
                   choices=["gru", "linear", "transformer",
                            "transformer-gaussian", "resblock"],
                   help="Head architecture. 'gru': default. 'linear': "
                        "diagnostic single-Linear probe. 'resblock': the "
                        "residual block of TimesFM as a decoder of one "
                        "latent (docs/residual_block_head.md). 'transformer': "
                        "causal/bidir transformer with 9-bin pinball "
                        "quantile output. 'transformer-gaussian': same "
                        "trunk but predicts (μ, log σ²) per step trained "
                        "with Gaussian NLL — closed-form quantiles via "
                        "inverse normal CDF at eval.")
    p.add_argument("--head-num-layers", type=int, default=6,
                   help="Transformer head: number of decoder layers. "
                        "Default 6 to mirror the backbone.")
    p.add_argument("--head-nhead", type=int, default=6,
                   help="Transformer head: number of attention heads. "
                        "Default 6 to mirror the backbone (H=384/64).")
    p.add_argument("--head-ffn-mult", type=float, default=4.0,
                   help="Transformer head: FFN hidden = ffn_mult * H.")
    p.add_argument("--head-dropout", type=float, default=0.1,
                   help="Dropout for transformer/GRU heads.")
    p.add_argument("--head-causal", default="true",
                   choices=["true", "false"],
                   help="Transformer head: causal mask (default true). "
                        "Set 'false' for a bidirectional head — required "
                        "when forecast_len > W=16 so the head can use "
                        "f_t..f_{t+k} to reconstruct multiple patches.")
    p.add_argument("--head-train-input", default="f_only",
                   choices=list(HEAD_TRAIN_INPUTS),
                   help="Training-time input layout to the head. "
                        "'f_only' (default): head sees f_0..f_{T-1} only "
                        "— the legacy training pattern. "
                        "'e_then_f': head sees [e_0..e_{T-1}, f_0..f_{T-1}] "
                        "(length 2T), loss applied at positions T..2T-1. "
                        "Matches the [e_ctx, rolled_f] input the head sees "
                        "at eval B-strategies, fixing a train-eval input "
                        "distribution mismatch. The forecast head, a "
                        "frequency family, a head bank and --reconstruction "
                        "forecaster read it, with a transformer head (the "
                        "layout needs a mask). --reconstruction encoder "
                        "does not read it; --mixed-rollout refuses it.")
    # -- Frequency family (src/freq_family.py) ------------------------------
    p.add_argument("--freq-family", default=None, choices=FAMILY_BODIES,
                   help="Train a family of forecast decoders in place of "
                        "the one standard head. The frequency of a row "
                        "selects its decoder (a member). Each member "
                        "decodes the --forecast-len values of the next "
                        "patch, as the standard head does. 'shared': one "
                        "head body with one output layer for each member. "
                        "'heads': one complete head for each member. Needs "
                        "a backbone with one patch size and the EWMA, the "
                        "prediction branch and --quantile-head.")
    p.add_argument("--freq-family-rule", default=None, choices=FAMILY_RULES,
                   help="The member that a row trains. 'strict' (default): "
                        "the member that scores its frequency. 'draw': one "
                        "member of the Moirai training range of its "
                        "frequency, drawn for each row at each step. The "
                        "score always uses the fixed member.")
    p.add_argument("--freq-family-members", default=None,
                   help="The member keys, as a comma list. Default: "
                        f"{','.join(map(str, FAMILY_MEMBERS))}. A frequency "
                        "class whose key is not in the list uses the member "
                        "16. So '16' gives a family of one member, which "
                        "trains as the standard head.")
    # -- Block sizes (src/block_head.py) --------------------------------------
    p.add_argument("--head-block-sizes", default=None,
                   help="Train a bank of forecast heads by block size on "
                        "one trunk, as a comma list of sizes among "
                        f"{','.join(map(str, BLOCK_SIZES))}, with {W}. "
                        "Default: none, the one standard head. The "
                        "frequency of a row selects its block size P, as "
                        "Moirai picks its inference patch size (S 128, T "
                        "64, H 32, else 16). Head P decodes P / 16 "
                        "consecutive latents together into the P values of "
                        "their block. The trunk is the transformer quantile "
                        "head, so the flag needs --head-arch transformer "
                        "--quantile-head --forecast-len 16, a backbone "
                        "with one patch size and the EWMA, and a stream "
                        "with frequency labels.")
    p.add_argument("--head-block-trunks", default="shared",
                   choices=TRUNK_MODES,
                   help="The trunks of the bank of --head-block-sizes. "
                        "'shared' (default): one trunk for every block "
                        "size, and one output layer per size. 'separate': "
                        "one full head per block size, with no shared "
                        "weight. Each trunk starts from the same weights, "
                        "and a row trains the trunk and the output layer "
                        "of its own size only. The batches, the steps and "
                        "the loss stay those of the shared bank. The head "
                        "file names the trunks block_body.<P>.*, and the "
                        "eval reads the mode off these keys.")
    # -- A head of one latent (src/latent_head.py) ------------------------------
    p.add_argument("--head-hidden-dim", type=int, default=None,
                   help="The hidden width of --head-arch resblock. Default: "
                        "the width of the backbone.")
    p.add_argument("--head-blocks", type=int, default=1,
                   help="N, the residual blocks of --head-arch resblock. The "
                        "first N - 1 blocks add to the latent, as in a "
                        "transformer, and the last one gives the values. "
                        "Default 1.")
    p.add_argument("--head-norm", default="none", choices=BLOCK_NORMS,
                   help="The norm of the blocks of --head-arch resblock. "
                        "'layer': a LayerNorm before each block, on its "
                        "branch. 'final': the same, and the last LayerNorm "
                        "is on the linear branch too. 'sphere': the latent "
                        "goes back to the norm sqrt(H) after each block that "
                        "adds to it. Default: no norm.")
    p.add_argument("--head-gated", action="store_true",
                   help="SwiGLU in the blocks of --head-arch resblock: the "
                        "hidden units are the product of the SiLU and a "
                        "linear gate.")
    p.add_argument("--head-block-dropout", type=float, default=0.0,
                   help="The dropout of the blocks of --head-arch resblock. "
                        "Default 0.")
    p.add_argument("--head-rollout-depth", type=int, default=0,
                   help="K, for a head of one latent (linear or resblock): "
                        "it also trains on the rolled copies f^(1) .. f^(K) "
                        "of the forecaster latent, with the feedback of the "
                        "eval. Copy j at position t decodes patch t + 1 + j, "
                        "and the loss is the mean of the K + 1 pinball "
                        "losses. Default 0: f^(0) only.")
    p.add_argument("--head-copy-share", type=float, default=None,
                   help="The weight of the copies 1 .. K together in the "
                        "loss, for --head-rollout-depth K. Copy 0 has the "
                        "rest. Default: each copy has the same weight.")
    p.add_argument("--head-seed", type=int, default=None,
                   help="The seed of the init, for a head of one latent. The "
                        "rows (the stream, the patch size and the split of "
                        "a head bank) keep --seed. So heads that differ in "
                        "--head-seed train on the same batches, and "
                        "train_forecasting_heads_shared.py gives them one "
                        "backbone pass. Default: --seed.")
    p.add_argument("--pass-rows", type=int, default=128,
                   help="For a head of one latent: the windows of one pass "
                        "of the frozen backbone. A step runs as many passes "
                        "as it needs. The GRU patch encoder takes 4.8 GiB "
                        "for 256 windows of 1,024 values.")
    p.add_argument("--pass-dtype", default="fp32", choices=["fp32", "fp16"],
                   help="For a head of one latent: the precision of the GRU, "
                        "the attention, the FFN and the convolution in the "
                        "pass of the frozen backbone. The residual stream, "
                        "the latents and the head stay in fp32.")
    p.add_argument("--amp-dtype", default="none",
                   choices=["none", "bf16", "fp16"],
                   help="Mixed-precision dtype for backbone fwd + head fwd + "
                        "loss. 'none' (default) = pure fp32 (byte-identical "
                        "to legacy). 'bf16' = autocast to bfloat16 (memory ~½) "
                        "— matches the contrastive trainer's convention. "
                        "'fp16' = float16 autocast (no GradScaler, matching "
                        "the contrastive trainer).")
    return p.parse_args(argv)


class CSVLogger:
    """Buffered per-step loss CSV logger.

    With ``append`` False, the logger starts a new file. A run from step 0
    must do so: queue.sh (#425) trains a failed job again from step 1, and
    its CSV must hold one try only. A run that continues from a checkpoint
    adds its rows. ``extra`` names more columns.
    """

    def __init__(self, path: str, flush_every: int = 100,
                 append: bool = False, extra=()):
        self.path = path
        self.flush_every = flush_every
        self._buffer = []
        self._file = open(path, "a" if append else "w", newline="")
        self._writer = csv.writer(self._file)
        if os.path.getsize(path) == 0:
            self._writer.writerow(["step", "loss", "hf_rows_consumed", *extra])
            self._file.flush()

    def log(self, step: int, loss: float, hf_rows_consumed: int, *extra):
        self._buffer.append([step, loss, hf_rows_consumed, *extra])
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        if self._buffer:
            self._writer.writerows(self._buffer)
            self._file.flush()
            self._buffer = []

    def close(self):
        self.flush()
        self._file.close()


class _NullContext:
    """Context manager no-op — used when AMP autocast is disabled."""
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return False


def build_head(args, head_config, forecast_len):
    """``(head, kind)``: the head --head-arch names, decoding
    ``forecast_len`` values per quantile."""
    H = head_config["H"]
    causal = args.head_causal == "true"
    shape = (f"({args.head_num_layers}L H{H} nhead{args.head_nhead} "
             f"{'causal' if causal else 'bidir'})")
    if args.head_arch == "linear":
        if args.quantile_head:
            return (LinearQuantileForecastingHead(H=H, forecast_len=forecast_len),
                    "linear-probe quantile (9 levels)")
        return (LinearForecastingHead(H=H, forecast_len=forecast_len),
                "linear-probe MSE (point)")
    if args.head_arch == "resblock":
        hidden, blocks = args.head_hidden_dim or H, args.head_blocks
        norm, dropout = args.head_norm, args.head_block_dropout
        shape = (f"{hidden}" if blocks == 1 else f"{blocks} x {hidden}") + (
            f", norm {norm}" if norm != "none" else "") + (
            f", dropout {dropout}" if dropout else "") + (
            ", gated" if args.head_gated else "")
        return (ResidualBlockQuantileHead(
            H=H, forecast_len=forecast_len, hidden_dim=hidden,
            num_blocks=blocks, norm=norm, dropout=dropout,
            gated=args.head_gated),
            f"residual block quantile (hidden {shape}, 9 levels)")
    if args.head_arch == "transformer":
        if not args.quantile_head:
            raise ValueError(
                "transformer head only implemented for quantile output; "
                "pass --quantile-head")
        return (TransformerQuantileForecastingHead(
            H=H, num_layers=args.head_num_layers, nhead=args.head_nhead,
            ffn_mult=args.head_ffn_mult, forecast_len=forecast_len,
            dropout=args.head_dropout, causal=causal), f"transformer-q {shape}")
    if args.head_arch == "transformer-gaussian":
        return (TransformerGaussianForecastingHead(
            H=H, num_layers=args.head_num_layers, nhead=args.head_nhead,
            ffn_mult=args.head_ffn_mult, forecast_len=forecast_len,
            dropout=args.head_dropout, causal=causal),
            f"transformer-gauss {shape}")
    config = dict(head_config, forecast_len=forecast_len)
    if args.quantile_head:
        return QuantileForecastingHead(**config), "quantile (9 levels)"
    return ForecastingHead(**config), "MSE (point)"


def refuse_bank_flags(args):
    """Refuse the flags a head bank (#412) cannot train with."""
    if args.reconstruction == "forecaster" or args.mixed_rollout > 0:
        raise SystemExit("A head bank (#412) trains the prediction branch "
                         "or --reconstruction encoder (#425). Drop "
                         "--reconstruction forecaster / --mixed-rollout.")
    if not args.quantile_head or args.head_arch == "transformer-gaussian":
        raise SystemExit("A head bank (#412) trains quantile heads on the "
                         "pinball loss. Pass --quantile-head, and a head "
                         "arch other than transformer-gaussian.")


def refuse_head_input(args):
    """SystemExit for an e_then_f layout that the run cannot train: its
    mask needs a transformer head, and --mixed-rollout builds its own
    layout. --reconstruction encoder reads e[t] only and ignores it."""
    if args.head_train_input != "e_then_f" or args.reconstruction == "encoder":
        return
    if args.mixed_rollout > 0:
        raise SystemExit("--mixed-rollout gives the head [f of the context, "
                         "rolled f]: drop --head-train-input e_then_f.")
    if args.head_arch not in ("transformer", "transformer-gaussian"):
        raise SystemExit(f"--head-train-input e_then_f masks the head input, "
                         f"and a {args.head_arch} head takes no mask: pass "
                         f"--head-arch transformer or transformer-gaussian, "
                         f"or --head-train-input f_only.")


def is_latent_run(args):
    """Whether the run trains a head of one latent on the frozen latents of
    :mod:`src.latent_head` (#486): the residual block, or the linear head
    with one of the flags of such a run."""
    return (args.head_arch == "resblock" or args.head_rollout_depth != 0
            or args.head_seed is not None)


def refuse_block_flags(args):
    """SystemExit for the flags of the residual blocks that a head cannot
    have."""
    if args.head_hidden_dim is not None and args.head_arch != "resblock":
        raise SystemExit("--head-hidden-dim is the hidden width of "
                         "--head-arch resblock.")
    for flag, given in (("--head-blocks", args.head_blocks != 1),
                        ("--head-norm", args.head_norm != "none"),
                        ("--head-block-dropout", args.head_block_dropout),
                        ("--head-gated", args.head_gated)):
        if given and args.head_arch != "resblock":
            raise SystemExit(f"{flag} is a flag of --head-arch resblock.")
    if args.head_blocks < 1:
        raise SystemExit("--head-blocks is 1 or more.")
    if args.head_norm == "sphere" and args.head_blocks == 1:
        raise SystemExit("--head-norm sphere acts after each block that adds "
                         "to the latent: pass --head-blocks 2 or more.")
    if not 0 <= args.head_block_dropout < 1:
        raise SystemExit("--head-block-dropout is in [0, 1).")


def refuse_latent_flags(args):
    """SystemExit for the flags that a head of one latent cannot train
    with."""
    refuse_block_flags(args)
    if args.pass_dtype != "fp32" and not is_latent_run(args):
        raise SystemExit("--pass-dtype is the precision of the frozen pass of "
                         "a head of one latent.")
    share = args.head_copy_share
    if share is not None and not (args.head_rollout_depth and 0 < share < 1):
        raise SystemExit("--head-copy-share is in (0, 1), for a run with "
                         "--head-rollout-depth 1 or more.")
    if not is_latent_run(args):
        return
    if args.head_arch not in ("linear", "resblock"):
        raise SystemExit("--head-rollout-depth and --head-seed train a head "
                         "that reads one latent: pass --head-arch linear or "
                         "resblock.")
    if not args.quantile_head:
        raise SystemExit("A head of one latent trains on the pinball loss: "
                         "pass --quantile-head.")
    for flag, given in (("--reconstruction", args.reconstruction),
                        ("--mixed-rollout", args.mixed_rollout > 0),
                        ("--freq-family", args.freq_family),
                        ("--head-block-sizes", args.head_block_sizes)):
        if given:
            raise SystemExit(f"A head of one latent trains the prediction "
                             f"branch alone: drop {flag}.")
    if args.head_rollout_depth < 0:
        raise SystemExit("--head-rollout-depth is 0 or more.")
    if args.pass_rows < 1:
        raise SystemExit("--pass-rows is 1 or more.")


def family_of_flags(args, use_bank, emit_labels):
    """``(body, rule, members)`` of the frequency family that the flags ask
    for, or None for the standard head. SystemExit for a family that this
    run cannot train: each of these cases would train one member only, or
    another target, with no error."""
    if args.freq_family is None:
        if args.freq_family_rule or args.freq_family_members:
            raise SystemExit("--freq-family-rule and --freq-family-members "
                             "set a frequency family: pass --freq-family.")
        return None
    if use_bank:
        raise SystemExit("--freq-family reads a backbone with one patch size "
                         "and the EWMA. This checkpoint trains a head bank "
                         "(#412): it has patch sizes or the mean/std scaling.")
    if args.reconstruction or args.mixed_rollout > 0:
        raise SystemExit("--freq-family trains the prediction branch. Drop "
                         "--reconstruction / --mixed-rollout.")
    if not args.quantile_head or args.head_arch == "transformer-gaussian":
        raise SystemExit("--freq-family trains quantile heads on the pinball "
                         "loss. Pass --quantile-head, and a head arch other "
                         "than transformer-gaussian.")
    if args.forecast_len != W:
        raise SystemExit(f"Each member of a frequency family decodes the {W} "
                         f"values of the next patch: pass --forecast-len {W}, "
                         f"not {args.forecast_len}.")
    if not emit_labels:
        raise SystemExit("--freq-family needs the frequency label of each "
                         "row. The stream of this backbone gives none: the "
                         "backbone has no label embedding.")
    try:
        members = check_family_members(
            (args.freq_family_members.split(",")
             if args.freq_family_members else FAMILY_MEMBERS))
    except ValueError as error:
        raise SystemExit(f"--freq-family-members: {error}")
    return args.freq_family, args.freq_family_rule or "strict", members


def block_sizes_of_flags(args, use_bank, emit_labels):
    """The block sizes that --head-block-sizes asks for
    (:mod:`src.block_head`), or None for the standard head. SystemExit for
    a bank that this run cannot train: each of these cases would train one
    head only, or another target, with no error."""
    if args.head_block_sizes is None:
        if args.head_block_trunks != "shared":
            raise SystemExit("--head-block-trunks sets the trunks of a "
                             "block head: pass --head-block-sizes too.")
        return None
    if use_bank:
        raise SystemExit("--head-block-sizes reads a backbone with one patch "
                         "size and the EWMA. This checkpoint trains a head "
                         "bank (#412): it has patch sizes or the mean/std "
                         "scaling.")
    if args.freq_family:
        raise SystemExit("--head-block-sizes and --freq-family are two banks "
                         "of decoders: pass one of them.")
    if args.reconstruction or args.mixed_rollout > 0:
        raise SystemExit("--head-block-sizes trains the prediction branch. "
                         "Drop --reconstruction / --mixed-rollout.")
    if not args.quantile_head or args.head_arch != "transformer":
        raise SystemExit("The trunk of a block head is the transformer "
                         "quantile head: pass --head-arch transformer and "
                         "--quantile-head.")
    if args.forecast_len != W:
        raise SystemExit(f"A block head decodes blocks of latents of {W} "
                         f"values: pass --forecast-len {W}, not "
                         f"{args.forecast_len}.")
    if not emit_labels:
        raise SystemExit("--head-block-sizes needs the frequency label of "
                         "each row. The stream of this backbone gives none: "
                         "the backbone has no label embedding.")
    try:
        return check_block_sizes(args.head_block_sizes.split(","))
    except ValueError as error:
        raise SystemExit(f"--head-block-sizes: {error}")


def share_line(counter, keys):
    """``'16: 20 (62.5%), 32: 12 (37.5%)'``: the count of each key and its
    share of the total."""
    total = max(sum(counter.values()), 1)
    return ", ".join(f"{k}: {counter[k]} ({100 * counter[k] / total:.1f}%)"
                     for k in keys)


def seed_everything(seed):
    """Seed torch on the CPU and on each GPU, and numpy."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def backbone_config(args, sd):
    """``(config, head_config)``: the shape of the frozen backbone that the
    checkpoint ``sd`` holds, from the defaults, the flags and what the
    checkpoint names, and the head shape that reads it. Writes the values
    it detects to ``args``. Each call starts from the defaults, so the jobs
    of one process (#425) share no config."""
    config, head_config = dict(BACKBONE_CONFIG), dict(HEAD_CONFIG)
    # -- Load frozen backbone --------------------------------------------------
    # Backbone architecture overrides (CLI > defaults). head_config['H']
    # must follow the backbone's H so the head input width matches.
    global T_RAW
    if args.t_raw is not None:
        T_RAW = args.t_raw
    if args.n_channels is not None:
        config["C"] = args.n_channels
    if args.d_model is not None:
        config["H"] = args.d_model
        head_config["H"] = args.d_model
    if args.n_heads is not None:
        config["nhead"] = args.n_heads
    if args.num_layers is not None:
        config["num_layers"] = args.num_layers
    if args.forecaster_d_model is not None:
        config["forecaster_d_model"] = args.forecaster_d_model
    if args.forecaster_n_heads is not None:
        config["forecaster_n_heads"] = args.forecaster_n_heads
    if args.encoder_type is not None:
        config["encoder_type"] = args.encoder_type
    # #482: the checkpoint names its patch encoder and the kernel of its
    # convolution. It wins over the flags and the defaults.
    detected = (encoder_type_of(sd, config["encoder_type"]),
                depthwise_conv_of(sd, config["depthwise_conv"]))
    if detected != (config["encoder_type"], config["depthwise_conv"]):
        print(f"  [head-train] the checkpoint names encoder_type={detected[0]} "
              f"and depthwise_conv={detected[1]}")
    config["encoder_type"], config["depthwise_conv"] = detected

    # Auto-detect freq_emb_dim and seasonality_emb_dim from the checkpoint
    # if not explicitly set.
    if args.freq_emb_dim is None:
        w = sd.get("freq_embedding.embedding.weight")
        if w is not None:
            args.freq_emb_dim = w.shape[1]
            print(f"  [head-train] auto-detected freq_emb_dim={args.freq_emb_dim} "
                  f"from backbone checkpoint")
        else:
            args.freq_emb_dim = 0
    if args.seasonality_emb_dim is None:
        w = sd.get("seasonality_embedding.embedding.weight")
        if w is not None:
            args.seasonality_emb_dim = w.shape[1]
            print(f"  [head-train] auto-detected "
                  f"seasonality_emb_dim={args.seasonality_emb_dim} "
                  f"from backbone checkpoint")
        else:
            args.seasonality_emb_dim = 0
    config["freq_emb_dim"] = args.freq_emb_dim
    config["seasonality_emb_dim"] = args.seasonality_emb_dim
    config["rev_norm_kind"] = args.rev_norm_kind
    # #419: the frequency table's row count is the vocabulary (10: v1, every
    # earlier model), and a buffer marks a normaliser that skips zero
    # padding. Both rebuild the backbone the checkpoint trained.
    freq_w = sd.get("freq_embedding.embedding.weight")
    if freq_w is not None:
        config["num_freqs"] = freq_w.shape[0]
    zero_pad = "rev_norm.leading_zero_pad" in sd
    config["rev_norm_skip_leading_zeros"] = zero_pad
    if not zero_pad and (args.gift_pretrain_index or args.gift_pretrain_root):
        raise SystemExit("--gift-pretrain-index and --gift-pretrain-root read "
                         "the stream of a zero-padding backbone (#419), and "
                         "this backbone has none: its head trains on "
                         "--hf-repo. Drop them.")
    # #421: the bound of the GRU input, when the backbone trained with one.
    config["gru_input_bound"] = gru_input_bound_of(sd)
    # #412: the checkpoint names its patch sizes (#417) and the mean/std
    # scaling (#421). Such a backbone gets one head per patch size, trained
    # as the backbone trained: sizes, split and statistics per row.
    patch_sizes = multi_patch_sizes_of(sd)
    config["multi_patch_sizes"] = patch_sizes
    if "rev_norm.mean_std_scaling" in sd and args.rev_norm_kind != "meanstd":
        print(f"  [head-train] the checkpoint names the mean/std scaling "
              f"(#421); --rev-norm-kind {args.rev_norm_kind} is not read")
        args.rev_norm_kind = "meanstd"
    config["rev_norm_kind"] = args.rev_norm_kind
    use_bank = bool(patch_sizes) or args.rev_norm_kind == "meanstd"
    if use_bank:
        refuse_bank_flags(args)
    if zero_pad and (args.reconstruction == "forecaster"
                     or args.mixed_rollout > 0):
        raise SystemExit(
            "This backbone trained on zero-padded GiftEvalPretrain windows "
            "(#419). Its head masks the padded targets of the prediction "
            "branch and of --reconstruction encoder (#425) only. Drop "
            "--reconstruction forecaster / --mixed-rollout.")
    # Auto-detect CLIP-style learnable τ from the checkpoint (#28). If
    # log_inv_tau is in the state_dict, we must instantiate the backbone
    # with learnable_tau=True so load_state_dict succeeds. The head loss
    # doesn't use τ, so this is just to keep the param around.
    if "log_inv_tau" in sd:
        config["learnable_tau"] = True
        print(f"  [head-train] auto-detected learnable τ "
              f"(log_inv_tau={sd['log_inv_tau'].item():.4f}, "
              f"τ={float((-sd['log_inv_tau']).exp()):.4f}) from backbone checkpoint")
    # Auto-detect num_encoder_layers from transformer.encoder_layers.<N>.* keys.
    # Encoder-forecaster backbones (2026-05-10) prepend N causal layers before
    # the forecaster, and their state_dict has the matching keys. Old backbones
    # have an empty encoder stack and the keys are absent → defaults to 0.
    enc_layer_idxs = set()
    for k in sd:
        if k.startswith("transformer.encoder_layers."):
            try:
                enc_layer_idxs.add(int(k.split(".")[2]))
            except (IndexError, ValueError):
                continue
    if enc_layer_idxs:
        config["num_encoder_layers"] = max(enc_layer_idxs) + 1
        print(f"  [head-train] auto-detected num_encoder_layers="
              f"{config['num_encoder_layers']} from backbone checkpoint")
    # Auto-detect the b1024 collapse-fix norms (#322): QK-norm (q_norm/k_norm) and
    # attention-output RMSNorm (attn_out_rms) add per-layer params to encoder +
    # forecaster layers. Build with the matching flags so _qk_aon backbones load
    # cleanly. Absent keys -> flags stay False (older backbones unaffected).
    if any(k.endswith(".q_norm.weight") for k in sd):
        config["qk_norm"] = True
        print("  [head-train] auto-detected qk_norm=True from backbone checkpoint")
    if any(k.endswith(".attn_out_rms.weight") for k in sd):
        config["attn_out_norm"] = True
        print("  [head-train] auto-detected attn_out_norm=True from backbone checkpoint")
    # Auto-detect a CPC multi-step forecaster (#316). Two families:
    #   transformer.cpc_layers.<N>.*  → 'cpc'        (K transformer-1L heads, #1)
    #   transformer.cpc_heads.<N>.*   → 'linear_cpc' (K linear heads, #2/#3)
    # Build with the matching forecaster_kind + K so load_state_dict succeeds.
    # For 'cpc' the bottleneck dim is read from cpc_down.0.weight. Either way
    # extract_forecaster_latents returns the next-step (k=1) head.
    lin_idxs = set()
    for k in sd:
        if k.startswith("transformer.cpc_heads."):
            try:
                lin_idxs.add(int(k.split(".")[2]))
            except (IndexError, ValueError):
                continue
    if lin_idxs:
        config["forecaster_kind"] = "linear_cpc"
        config["cpc_k_steps"] = max(lin_idxs) + 1
        print(f"  [head-train] auto-detected linear_cpc forecaster "
              f"(K={config['cpc_k_steps']}) from checkpoint")
    cpc_head_idxs = set()
    for k in sd:
        if k.startswith("transformer.cpc_layers."):
            try:
                cpc_head_idxs.add(int(k.split(".")[2]))
            except (IndexError, ValueError):
                continue
    if cpc_head_idxs:
        config["forecaster_kind"] = "cpc"
        config["cpc_k_steps"] = max(cpc_head_idxs) + 1
        w = sd.get("transformer.cpc_down.0.weight")
        if w is not None:
            config["forecaster_d_model"] = w.shape[0]
            args.forecaster_d_model = w.shape[0]
        print(f"  [head-train] auto-detected cpc forecaster "
              f"(K={config['cpc_k_steps']}, "
              f"d={config.get('forecaster_d_model')}) from checkpoint")
    if args.rev_norm_kind == "ewma":
        config["rev_norm_span"] = args.rev_norm_span
    # Auto-detect patch_stats from the encoder's first projection input width.
    # The GRU encoder stores `encoder.skip.weight` of shape [H, encoder_input].
    # MLP-style encoders store `encoder.linear1.weight` similarly. Either way
    # the in-features tells us W + freq_emb_dim + (2 if patch_stats else 0).
    if args.patch_stats == "auto":
        from src.norm import PATCH_STATS_DIM
        W = config["W"]
        skip_w = sd.get("encoder.skip.weight")
        if skip_w is None:
            skip_w = sd.get(f"encoder.encoders.{W}.skip.weight")
        linear1_w = sd.get("encoder.linear1.weight")
        ref = skip_w if skip_w is not None else linear1_w
        if ref is None:
            args.patch_stats = "none"
        else:
            in_features = ref.shape[1]
            extra = in_features - W - args.freq_emb_dim - args.seasonality_emb_dim
            if extra == 0:
                args.patch_stats = "none"
            elif extra == PATCH_STATS_DIM:
                # Default to 'diff' on auto — the only kind we plan to ship.
                args.patch_stats = "diff"
            else:
                raise ValueError(
                    f"Unexpected encoder in_features={in_features}: extra "
                    f"width={extra} doesn't match W ({W}) + freq_emb_dim "
                    f"({args.freq_emb_dim}) + seasonality_emb_dim "
                    f"({args.seasonality_emb_dim}) + 0 or {PATCH_STATS_DIM}.")
        print(f"  [head-train] auto-detected patch_stats={args.patch_stats}")
    config["patch_stats_kind"] = args.patch_stats
    return config, head_config


def load_frozen_backbone(args, config, sd, device):
    """The backbone of ``config`` with the weights of ``sd``, frozen."""
    backbone = ConfigurableModel(**config)
    # Drops the pretraining-only branches (CPC-InfoNCE `cpc_w1.*`, the EMA
    # teacher's `teacher_*`) so the strict load matches the head-time
    # backbone, and — under --encoder-source teacher (#393) — promotes the
    # teacher's encoder weights into the student's slots first.
    sd = prepare_backbone_state_dict(sd, args.encoder_source)
    backbone.load_state_dict(sd)
    backbone = backbone.to(device)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False
    print(f"Backbone loaded from {args.backbone_path} "
          f"({count_parameters(backbone):,} params, frozen, "
          f"encoder={args.encoder_source})")
    return backbone


def build_job_head(args, config, head_config, use_bank, device,
                   family=None, block_sizes=None):
    """``(head, kind)``: the head of one run, on ``device``. ``family``
    (:func:`family_of_flags`) asks for a frequency family, ``block_sizes``
    (:func:`block_sizes_of_flags`) for a block head."""
    if block_sizes is not None:
        body, _ = build_head(args, head_config, W)
        trunks = args.head_block_trunks
        head = BlockSizeHead(body, block_sizes, trunks).to(device)
        shared = ("the trunk of a transformer quantile head, and one "
                  "output layer per size P")
        separate = ("one trunk of a transformer quantile head and one "
                    "output layer per size P, with no shared weight, each")
        head_kind = (f"block head, sizes {block_sizes}: "
                     f"{shared if trunks == 'shared' else separate} "
                     f"decoding P / {W} latents into P values")
    elif family is not None:
        body, _, members = family
        try:
            head = FrequencyFamilyHead(
                lambda: build_head(args, head_config, args.forecast_len)[0],
                members, body).to(device)
        except ValueError as error:
            raise SystemExit(f"--freq-family {body}: {error}")
        head_kind = (f"frequency family, body {body}, members {members}, "
                     f"each a {args.head_arch} quantile head decoding the "
                     f"{args.forecast_len} values of the next patch")
    elif use_bank:
        sizes = config["multi_patch_sizes"] or (config["W"],)
        built = {p: build_head(args, head_config, p) for p in sizes}
        head = ForecastingHeadBank(
            {p: h for p, (h, _) in built.items()}).to(device)
        head_kind = (f"bank of {len(sizes)} heads, sizes {sizes}, each "
                     f"{built[sizes[0]][1]} decoding its P values (#412)")
    else:
        head, head_kind = build_head(args, head_config, args.forecast_len)
        head = head.to(device)
    n_head_params = count_parameters(head)
    print(f"Forecasting head [{head_kind}]: {n_head_params:,} trainable params")
    return head, head_kind


class HeadJob:
    """One head on its frozen backbone: the state and the steps of one run
    of this script.

    :func:`main` trains one job. ``train_forecasting_heads_shared.py``
    (#425) trains several jobs on one data stream: each job keeps its own
    backbone, head, optimizer, seed and files, and takes the steps of its
    solo run.
    """

    def __init__(self, args):
        self.args = args
        device = self.device = torch.device(args.device)
        # Reproducibility
        seed_everything(args.seed)
        os.makedirs(args.save_dir, exist_ok=True)
        sd = torch.load(args.backbone_path, map_location=device, weights_only=True)
        config, head_config = backbone_config(args, sd)
        self.C = config["C"]
        self.zero_pad = config["rev_norm_skip_leading_zeros"]
        self.patch_sizes = config["multi_patch_sizes"]
        self.use_bank = bool(self.patch_sizes) or args.rev_norm_kind == "meanstd"
        # #425: the latent that --reconstruction encoder reads. The eval
        # reads it off the same checkpoint.
        self.recon_latent = reconstruction_latent_of(sd)
        freq_w = sd.get("freq_embedding.embedding.weight")
        self.freq_vocab = vocab_of_rows(freq_w.shape[0]) if freq_w is not None else "v1"
        self.emit_labels = (args.freq_emb_dim > 0 or args.seasonality_emb_dim > 0)
        refuse_head_input(args)
        # #486: a head of one latent, on latents that several heads share.
        refuse_latent_flags(args)
        self.latent_run, self.depth = is_latent_run(args), args.head_rollout_depth
        self.config = config
        # The frequency family of the run, and the rows that each member
        # trained.
        self.family = family_of_flags(args, self.use_bank, self.emit_labels)
        self.member_rows = collections.Counter()
        # The block sizes of the run, and the rows that each size trained.
        self.block_sizes = block_sizes_of_flags(args, self.use_bank,
                                                self.emit_labels)
        self.size_rows = collections.Counter()
        self.backbone = load_frozen_backbone(args, config, sd, device)
        if args.pass_dtype != "fp32":
            set_pass_dtype(self.backbone, args.pass_dtype)
        if self.latent_run:
            seed_everything(args.seed if args.head_seed is None
                            else args.head_seed)
        head, self.head_kind = build_job_head(
            args, config, head_config, self.use_bank, device, self.family,
            self.block_sizes)
        optimizer = optim.AdamW(
            head.parameters(),
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
            eps=args.eps,
        )

        # Schedule defaults: WSD → 80% stable + 20% cooldown if user didn't set.
        if args.decay_start_step is None:
            args.decay_start_step = int(0.8 * args.total_steps)
        print(f"Optimizer: AdamW lr={args.lr} betas=({args.beta1},{args.beta2}) "
              f"wd={args.weight_decay} eps={args.eps}")
        print(f"Schedule: {args.schedule} warmup={args.warmup_steps} "
              f"decay_start={args.decay_start_step} "
              f"final_ratio={args.final_lr_ratio}")

        # -- Resume --------------------------------------------------------
        start_step = 0
        best_loss = float("inf")
        best_loss_step = 0

        if args.resume:
            ckpt = torch.load(args.resume, map_location=device, weights_only=True)
            head.load_state_dict(ckpt)
            # Try loading optimizer + metadata from companion file
            optim_path = args.resume.replace(".pth", "_optimizer.pth")
            if os.path.exists(optim_path):
                meta = torch.load(optim_path, map_location=device, weights_only=False)
                optimizer.load_state_dict(meta["optimizer_state_dict"])
                start_step = meta.get("step", 0)
                best_loss = meta.get("best_loss", float("inf"))
                best_loss_step = meta.get("best_loss_step", 0)
                print(f"Resumed from {args.resume} at step {start_step} "
                      f"(best_loss={best_loss:.6f})")
            else:
                print(f"Loaded head weights from {args.resume} (no optimizer state)")

        rows_per_step = args.batch_size * self.C
        if args.no_resume_data_skip:
            hf_rows_consumed = args.skip_rows
            print(f"  [data] --no-resume-data-skip: starting from HF offset "
                  f"{args.skip_rows} (NOT {start_step * rows_per_step + args.skip_rows})")
        else:
            hf_rows_consumed = start_step * rows_per_step + args.skip_rows
        self.head, self.optimizer = head, optimizer
        self.start_step, self.best_loss = start_step, best_loss
        self.best_loss_step = best_loss_step
        self.rows_per_step, self.hf_rows_consumed = rows_per_step, hf_rows_consumed
        self.ema_loss, self.ema_decay, self.nan_skips = None, 0.99, 0
        self.csv_logger, self.t0 = None, None

    def data_key(self):
        """What decides the batches of this run. Runs with one key read the
        same batches in the same order, so one stream feeds them all (#425).
        """
        args = self.args
        stream = (("GiftEvalPretrain", args.seed, self.freq_vocab,
                   args.gift_pretrain_index, args.gift_pretrain_root)
                  if self.zero_pad else ("hf", args.hf_repo, args.hf_path))
        synth = ((args.mix_ratio, args.synth_seed if args.synth_seed is not None
                  else args.seed + 20_000) if args.mix_ratio > 0 else ())
        return (stream, synth, self.emit_labels, self.C, args.batch_size,
                self.hf_rows_consumed, self.start_step, args.total_steps)

    def pass_key(self):
        """What decides the frozen latents of this run, on one data stream.
        The runs of one key share the backbone and its pass. None for a run
        that makes its own input (it is not a latent run)."""
        if not self.latent_run:
            return None
        args = self.args
        return (os.path.abspath(args.backbone_path), args.encoder_source,
                str(self.device), args.seed, args.forecast_len,
                args.pass_rows, args.amp_dtype, args.pass_dtype,
                tuple(sorted((k, str(v)) for k, v in self.config.items())))

    def data_loader(self):
        """The data stream of this run."""
        args, C, freq_vocab = self.args, self.C, self.freq_vocab
        zero_pad, emit_labels = self.zero_pad, self.emit_labels
        hf_rows_consumed = self.hf_rows_consumed
        # #419: the head of a zero-padding backbone reads the stream the
        # backbone trained on, in the vocabulary its checkpoint holds.
        real_rows = None
        if zero_pad:
            from src.gift_pretrain import stream_factory
            real_rows = stream_factory(
                [args.seed, hf_rows_consumed], C, freq_vocab,
                args.gift_pretrain_index, args.gift_pretrain_root)
            print(f"Data: the backbone trained on GiftEvalPretrain with zero "
                  f"padding (#419): the head trains on the same stream, "
                  f"vocabulary {freq_vocab}, padded targets skipped. "
                  f"--hf-repo/--hf-path are not read.")
        if args.mix_ratio > 0 or emit_labels:
            # Use the mixed loader when we need labels, even if mix_ratio=0
            # (it falls through to MixedPeriodicLoader with synth_bs=0 and
            # yields the (x, freq_ids, seasonality_ids) tuples extract_*_latents
            # consumes).
            synth_seed = args.synth_seed if args.synth_seed is not None else args.seed + 20_000
            data_loader = create_mixed_periodic_dataloader(
                repo_id=args.hf_repo, batch_size=args.batch_size, C=C,
                mix_ratio=args.mix_ratio,
                path_in_repo=args.hf_path, skip_rows=hf_rows_consumed,
                seed=synth_seed, emit_freq_ids=emit_labels,
                real_rows=real_rows,
            )
            synth_bs = int(round(args.batch_size * args.mix_ratio))
            hf_bs = args.batch_size - synth_bs
            print(f"Data: MIX {(1-args.mix_ratio)*100:.0f}% HF + "
                  f"{args.mix_ratio*100:.0f}% synth, hf_bs={hf_bs}, "
                  f"synth_bs={synth_bs}, synth_seed={synth_seed}, "
                  f"emit_labels={emit_labels}")
        elif real_rows is not None:
            data_loader = real_rows(args.batch_size, False)
        else:
            data_loader = create_hf_dataloader(
                args.hf_repo, batch_size=args.batch_size, C=C,
                path_in_repo=args.hf_path, skip_rows=hf_rows_consumed)
            print(f"Data: HF streaming from {args.hf_repo}/{args.hf_path} "
                  f"(skip={hf_rows_consumed} rows)")
        return data_loader

    def start(self):
        """Open the loss CSV, describe the run and start its clock."""
        args = self.args
        csv_path = os.path.join(args.save_dir, f"{args.run_name}_losses.csv")
        # With rolled copies, one more column for the loss of each copy.
        copies = [f"loss_f{j}" for j in range(self.depth + 1)] if self.depth else ()
        self.csv_logger = CSVLogger(csv_path, append=self.start_step > 0,
                                    extra=copies)
        print(f"Loss CSV: {csv_path}")

        print(f"\nTraining for {args.total_steps} steps, bs={args.batch_size}, "
              f"lr={args.lr}, forecast_len={args.forecast_len}")
        if self.use_bank:
            print(f"Head bank (#412): each row draws its patch size from its "
                  f"frequency's range {'and its split ' if args.rev_norm_kind == 'meanstd' else ''}"
                  f"as the backbone trained, and trains the head of that size. "
                  f"--forecast-len is not read.")
        if self.family:
            body, rule, members = self.family
            print(f"Frequency family: body {body}, rule {rule}, members "
                  f"{members}. The frequency of each row selects the "
                  f"decoder that it trains. Each decoder reads the latents "
                  f"at patch size {W} and decodes the next "
                  f"{args.forecast_len} values.")
        if self.block_sizes is not None:
            print(f"Block head: sizes {self.block_sizes}. The frequency of "
                  f"each row selects the block size P that it trains. Head "
                  f"P decodes P / {W} consecutive latents into the P values "
                  f"of their block.")
        if self.latent_run:
            print(f"Head of one latent: it reads f^(0) to f^({self.depth}), "
                  f"head seed {args.head_seed}, {args.pass_rows} windows in "
                  f"one backbone pass, in {args.pass_dtype}.")
        if args.reconstruction:
            print(f"RECONSTRUCTION mode: {args.reconstruction} "
                  f"(head decodes what latent represents, not future)")
        if args.reconstruction == "encoder" and self.recon_latent == "output":
            print("  The checkpoint holds a value head (#415, a copy of "
                  "Moirai): the head reads the output of the transformer at "
                  "each patch, the latent that the value head reads.")
        if args.mixed_rollout > 0:
            print(f"Mixed-rollout mode: {args.mixed_rollout} rolled tokens per step "
                  f"(48 context patches + {args.mixed_rollout} rolled)")
        print(f"Checkpoints: {args.save_dir}/{args.run_name}_*.pth")
        sys.stdout.flush()
        self.t0 = time.time()

    def row_members(self, freq_ids, n):
        """The family member that each latent row of a batch of ``n``
        samples trains (:func:`src.freq_family.family_row_members`), one
        key for each channel of each sample. Counts the samples of each
        member."""
        _, rule, members = self.family
        drawn = family_row_members(freq_ids, n, rule, members)
        self.member_rows.update(drawn.tolist())
        return drawn.repeat_interleave(self.C)

    def row_sizes(self, freq_ids, n):
        """The block size of each latent row of a batch of ``n`` samples
        (:func:`src.block_head.row_block_sizes`), one for each channel of
        each sample. Counts the samples of each size."""
        sizes = row_block_sizes(freq_ids, n, self.block_sizes)
        self.size_rows.update(sizes.tolist())
        return sizes.repeat_interleave(self.C)

    def train_step(self, step, batch):
        """One optimizer step on one batch of the stream."""
        if self.latent_run:
            groups = self.frozen_pass(step, batch)
            self.roll(groups, self.depth)
            self.latent_step(step, groups)
            return
        self.prepare_step(step)
        self.apply_step(step, self.batch_loss(batch))

    def frozen_pass(self, step, batch):
        """The groups of frozen latents of one batch (:mod:`src.latent_head`),
        with f^(0) only. :meth:`roll` adds the rolled copies."""
        x, freq_ids, seasonality_ids = self.on_device(batch)
        labels = dict(freq_ids=freq_ids, seasonality_ids=seasonality_ids)
        with self.autocast():
            if not self.use_bank:
                return forecaster_groups(self.backbone, x,
                                         self.args.forecast_len,
                                         self.args.pass_rows, **labels)
            with row_draws(self.args.seed, step):
                return bank_groups(self.backbone, x, self.patch_sizes,
                                   self.args.pass_rows, **labels)

    def roll(self, groups, depth):
        """Add the rolled copies up to f^(depth) to the groups."""
        with self.autocast():
            for group in groups:
                group.roll(self.backbone, depth)

    def latent_step(self, step, groups):
        """One optimizer step on the frozen latents of one batch. The groups
        can hold more copies than this run reads. With rolled copies, each
        copy has its own backward pass, so one graph is in memory at a time.
        """
        self.prepare_step(step)
        if not self.depth:
            with self.autocast():
                losses = latent_head_losses(self.head, groups, 0)
            self.apply_step(step, losses.mean())
            return
        share, losses = self.args.head_copy_share, []
        for j, weight in enumerate(copy_weights(self.depth, share)):
            with self.autocast():
                loss = latent_copy_loss(self.head, groups, j)
            (weight * loss).backward()
            losses.append(loss.detach())
        losses = torch.stack(losses)
        self.apply_step(step, copy_mean(losses, share), losses.tolist(),
                        backward=False)

    def on_device(self, batch):
        """``(x, freq_ids, seasonality_ids)`` of one batch of the stream, on
        the device of the run. The ids are None for a batch with no label."""
        parts = batch if isinstance(batch, tuple) else (batch, None, None)
        return tuple(None if t is None else t.to(self.device) for t in parts)

    def autocast(self):
        """The autocast of --amp-dtype."""
        # AMP autocast wraps the (frozen) backbone forward + head forward +
        # loss. No GradScaler — matches the contrastive trainer's convention
        # (bf16's range matches fp32, and for fp16 we skip the scaler too).
        # Pinball / Gaussian-NLL / MSE losses don't have F.normalize-style
        # fp32 promotion, so no `to(amp_dtype)` cast trick is needed here
        # (unlike the contrastive trainer's `f_lat.to(amp_dtype)`).
        amp_dtype = (torch.bfloat16 if self.args.amp_dtype == "bf16"
                     else torch.float16 if self.args.amp_dtype == "fp16"
                     else None)
        return (torch.amp.autocast('cuda', dtype=amp_dtype)
                if amp_dtype is not None else _NullContext())

    def prepare_step(self, step):
        """The state of the head and of the optimizer before one step."""
        args, optimizer = self.args, self.optimizer
        self.head.train()
        optimizer.zero_grad()

        # Apply schedule before this step's update.
        mult = lr_multiplier(
            step - 1, args.total_steps, args.schedule,
            args.warmup_steps, args.decay_start_step, args.final_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = args.lr * mult
        self.hf_rows_consumed += self.rows_per_step

    def batch_loss(self, batch):
        """The loss of one batch of a run that makes its own input."""
        args, device = self.args, self.device
        backbone, head = self.backbone, self.head
        zero_pad, use_bank = self.zero_pad, self.use_bank
        patch_sizes = self.patch_sizes
        x, freq_ids, seasonality_ids = self.on_device(batch)
        with self.autocast():
            if use_bank:
                # #412: each row reads its patch size and trains that
                # size's head. loc and scale read the context before the
                # split, and the loss counts the values after it. #425:
                # a reconstruction head decodes the encoder latent of each
                # patch into the values of that patch.
                x_norm, sample_sizes, keep = bank_training_inputs(
                    backbone, x, freq_ids, patch_sizes)
                loss = bank_quantile_loss(
                    backbone, head, x_norm, sample_sizes, keep,
                    freq_ids=freq_ids, seasonality_ids=seasonality_ids,
                    reconstruction=args.reconstruction == "encoder",
                    latent=self.recon_latent, layout=args.head_train_input)
            elif self.block_sizes is not None:
                # A block head: the trunk runs once on the layout of every
                # row. Then the rows of each block size P decode their
                # blocks of P / W latents with the output layer of P. With
                # separate trunks, the rows of P read the trunk of P.
                f_bc, x_norm, e_bc = extract_forecaster_latents(
                    backbone, x, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids, with_encoder=True)
                seq, mask, start = forecast_head_input(
                    backbone, x, f_bc, args.head_train_input, e_bc=e_bc,
                    freq_ids=freq_ids, seasonality_ids=seasonality_ids)
                keep = ~backbone.rev_norm.pad_mask if zero_pad else None
                row_sizes = self.row_sizes(freq_ids, x.shape[0])
                loss = block_head_loss(
                    head, head.features(seq, mask, row_sizes)[:, start:],
                    row_sizes, x_norm, keep)
            elif args.mixed_rollout > 0:
                # Mixed training: use first 48 patches as context, roll out N tokens
                N_roll = args.mixed_rollout
                T_ctx_raw = 48 * W  # 768 timesteps
                x_ctx = x[:, :T_ctx_raw, :]

                # Get encoder + forecaster latents from context
                e_bc, _ = extract_encoder_latents(
                    backbone, x_ctx, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids)
                f_ctx, x_norm_ctx = extract_forecaster_latents(
                    backbone, x_ctx, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids)
                T_ctx_patches = f_ctx.size(1)  # 48

                # Roll out N tokens in latent space
                future_f = rollout_latent(backbone, e_bc, N_roll)

                # Full sequence for head: [context_f, rolled_f]
                full_f = torch.cat([f_ctx, future_f], dim=1)  # (B*C, 48+N, H)

                # Targets: from full x_norm (need to normalize full sequence)
                with torch.no_grad():
                    if backbone.rev_norm is not None:
                        x_norm = backbone.rev_norm(x, mode='norm')
                    else:
                        x_norm = x

                # Choose target computation based on reconstruction mode
                if args.reconstruction:
                    targets, T_valid_full = compute_reconstruction_targets(
                        x_norm, W=W, output_len=args.forecast_len,
                        mode=args.reconstruction)
                else:
                    targets, T_valid_full = compute_valid_targets(
                        x_norm, W=W, forecast_len=args.forecast_len)
                targets = targets.to(device)

                # Take targets for our sequence positions only
                T_total = full_f.size(1)
                T_use = min(T_total, T_valid_full)
                preds = head(full_f)[:, :T_use, :]
                targets = targets[:, :T_use, :]

                if args.reconstruction and args.mixed_rollout > 0:
                    # R3 mode: loss only on rolled positions
                    preds = preds[:, T_ctx_patches:, :]
                    targets = targets[:, T_ctx_patches:, :]

                loss = torch.nn.functional.mse_loss(preds, targets)
            elif args.reconstruction == 'encoder' and args.quantile_head:
                # #425: the B4 quantile head on e[t] → patch t values, on
                # the pinball loss. Left padding (#419) counts in no term.
                e_bc, x_norm = extract_reconstruction_latents(
                    backbone, x, self.recon_latent, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids)
                keep = ~backbone.rev_norm.pad_mask if zero_pad else None
                loss = reconstruction_quantile_loss(
                    head(e_bc), x_norm, W, keep=keep,
                    output_len=args.forecast_len)

            elif args.reconstruction == 'encoder':
                # Encoder reconstruction: e[t] → patch t values
                e_bc, x_norm = extract_reconstruction_latents(
                    backbone, x, self.recon_latent, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids)
                targets, T_valid = compute_reconstruction_targets(
                    x_norm, W=W, output_len=args.forecast_len, mode='encoder')
                targets = targets.to(device)
                preds = head(e_bc)[:, :T_valid, :]
                loss = torch.nn.functional.mse_loss(preds, targets)

            elif args.reconstruction == 'forecaster':
                # Forecaster reconstruction: f[t] → patch t+1 values
                f_bc, x_norm, e_bc = extract_forecaster_latents(
                    backbone, x, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids, with_encoder=True)
                targets, T_valid = compute_reconstruction_targets(
                    x_norm, W=W, output_len=args.forecast_len, mode='forecaster')
                targets = targets.to(device)
                # e_then_f: the layout that B4 decodes at eval. Its mask
                # keeps the head from reading e_{p_f+1}, the encoder latent
                # of the target patch of f-position p_f (with a plain causal
                # mask the head copied the target: ema_loss fell below 0.12
                # against the true plateau of about 0.19).
                seq, mask, start = forecast_head_input(
                    backbone, x, f_bc, args.head_train_input, e_bc=e_bc,
                    freq_ids=freq_ids, seasonality_ids=seasonality_ids)
                preds = decode_forecast_head(head, seq, mask, start)
                f_slice = slice(0, T_valid)
                if isinstance(preds, tuple):
                    # Gaussian head: (mu, log_var) per position.
                    mu, log_var = preds
                    mu = mu[:, f_slice, :]
                    log_var = log_var[:, f_slice, :]
                    loss = gaussian_nll_loss(mu, log_var, targets)
                elif args.quantile_head:
                    preds = preds[:, f_slice, :, :]                   # (BC, T, Q, L)
                    loss = quantile_loss(preds, targets, QUANTILE_LEVELS)
                else:
                    preds = preds[:, f_slice, :]
                    loss = torch.nn.functional.mse_loss(preds, targets)

            else:
                # The prediction branch: f_t decodes the values of patch
                # t + 1. --head-train-input e_then_f gives the head the
                # layout that B4 decodes at eval (forecast_head_input).
                f_bc, x_norm, e_bc = extract_forecaster_latents(
                    backbone, x, freq_ids=freq_ids,
                    seasonality_ids=seasonality_ids, with_encoder=True)
                seq, mask, start = forecast_head_input(
                    backbone, x, f_bc, args.head_train_input, e_bc=e_bc,
                    freq_ids=freq_ids, seasonality_ids=seasonality_ids)
                targets, T_valid = compute_valid_targets(
                    x_norm, W=W, forecast_len=args.forecast_len)
                targets = targets.to(device)
                # A frequency family decodes each row with the member of
                # its frequency. All else is the standard head.
                members = (() if self.family is None else
                           (self.row_members(freq_ids, x.shape[0]),))
                preds = decode_forecast_head(head, seq, mask, start, *members)
                # #419: the padded targets of a zero-padding backbone.
                keep = (valid_target_keep(backbone.rev_norm.pad_mask, W,
                                          args.forecast_len)
                        if zero_pad else None)
                if args.quantile_head:
                    preds = preds[:, :T_valid, :, :]
                    loss = (quantile_loss(preds, targets, QUANTILE_LEVELS)
                            if keep is None else masked_quantile_loss(
                                preds, targets, keep, QUANTILE_LEVELS))
                else:
                    preds = preds[:, :T_valid, :]
                    loss = (torch.nn.functional.mse_loss(preds, targets)
                            if keep is None
                            else masked_mean((preds - targets) ** 2, keep))
        return loss

    def apply_step(self, step, loss, copy_losses=(), backward=True):
        """The optimizer step of one loss, with its log lines and its saves.
        ``copy_losses`` holds the loss of each rolled copy. ``backward``
        False: the gradients are already there."""
        args, head, optimizer = self.args, self.head, self.optimizer
        # NaN detection -- skip bad batches instead of crashing
        loss_val = loss.item()
        if math.isnan(loss_val) or math.isinf(loss_val):
            self.nan_skips += 1
            print(f"  [step {step}] NaN/Inf loss detected, skipping batch "
                  f"(total skips: {self.nan_skips})")
            sys.stdout.flush()
            optimizer.zero_grad()  # discard any partial gradients
            return

        # Backward + step
        if backward:
            loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
        optimizer.step()

        # EMA tracking
        if self.ema_loss is None:
            self.ema_loss = loss_val
        else:
            self.ema_loss = (self.ema_decay * self.ema_loss
                             + (1 - self.ema_decay) * loss_val)

        # Per-step CSV logging
        self.csv_logger.log(step, loss_val, self.hf_rows_consumed, *copy_losses)

        # Console logging
        if step % args.log_every == 0:
            elapsed = time.time() - self.t0
            sps = (step - self.start_step) / elapsed
            eta = (args.total_steps - step) / sps / 3600

            print(f"[{step:>7d}] loss={loss_val:.6f}  ema_loss={self.ema_loss:.6f}  "
                  f"{sps:.1f} sps  ETA {eta:.1f}h")
            sys.stdout.flush()

        # Best checkpoint
        if step % args.log_every == 0 and self.ema_loss < self.best_loss:
            self.best_loss = self.ema_loss
            self.best_loss_step = step
            path = os.path.join(args.save_dir, f"{args.run_name}_best.pth")
            _save_head(head, optimizer, path, step, self.best_loss,
                       self.best_loss_step, args.encoder_source)
            print(f"  -> New best: {path} (ema_loss={self.ema_loss:.6f})")

        # Periodic snapshot
        if step % args.save_every == 0:
            path = os.path.join(
                args.save_dir, f"{args.run_name}_{step // 1000}k.pth")
            _save_head(head, optimizer, path, step, self.best_loss,
                       self.best_loss_step, args.encoder_source)
            print(f"  -> Saved {path}")

    def write_speed(self, seconds, jobs=1, pass_seconds=None,
                    head_seconds=None, clock_sync=None):
        """Log the speed of the run and write it to ``<run>_speed.json``.

        ``seconds`` is the wall time of the steps, with the wait for the
        stream and, in a shared run, with the ``jobs`` of the process. Two
        times give the cost of this head alone: ``pass_seconds`` of its
        backbone passes and ``head_seconds`` of its own steps (None when the
        run did not measure them). ``clock_sync`` False: the clock of the two
        times did not wait for the GPU, so only their sum is usable."""
        steps = self.args.total_steps - self.start_step
        compute = (None if pass_seconds is None
                   else pass_seconds + head_seconds)
        record = dict(
            run=self.args.run_name, head=self.head_kind,
            head_params=count_parameters(self.head),
            head_seed=self.args.head_seed, rollout_depth=self.depth,
            pass_dtype=self.args.pass_dtype if self.latent_run else None,
            steps=steps,
            seconds=seconds, steps_per_second=steps / seconds, jobs=jobs,
            pass_seconds=pass_seconds, head_seconds=head_seconds,
            clock_sync=clock_sync,
            compute_steps_per_second=compute and steps / compute,
            device=(torch.cuda.get_device_name(self.device)
                    if self.device.type == "cuda" else "cpu"))
        path = os.path.join(self.args.save_dir,
                            f"{self.args.run_name}_speed.json")
        with open(path, "w") as f:
            json.dump(record, f, indent=1)
        print(f"Speed: {steps} steps in {seconds:.1f} s "
              f"({steps / seconds:.2f} steps/s, {jobs} jobs in the process)")

    def finish(self, **timing):
        """Save the final head and close the loss CSV. ``timing`` goes to
        :meth:`write_speed`."""
        args, head, optimizer = self.args, self.head, self.optimizer
        path = os.path.join(args.save_dir, f"{args.run_name}_final.pth")
        _save_head(head, optimizer, path, args.total_steps, self.best_loss,
                   self.best_loss_step, args.encoder_source)
        self.csv_logger.close()
        steps = f"steps {self.start_step + 1} to {args.total_steps}"
        if self.family:
            print(f"Frequency family: rule {self.family[1]}, {steps}, rows "
                  f"of each member: "
                  f"{share_line(self.member_rows, self.family[2])}")
        if self.block_sizes is not None:
            print(f"Block head: {steps}, rows of each block size: "
                  f"{share_line(self.size_rows, self.block_sizes)}")

        total = time.time() - self.t0
        print(f"\nDone in {total / 3600:.1f}h. "
              f"Best loss={self.best_loss:.6f} at step {self.best_loss_step}")
        self.write_speed(total, **timing)


def main():
    job = HeadJob(parse_args())
    data_loader = job.data_loader()
    data_iter = iter(data_loader)
    job.start()
    for step in range(job.start_step + 1, job.args.total_steps + 1):
        # Data loading — when emit_labels is on, the dataloader yields
        # (x, freq_ids, seasonality_ids). Otherwise it yields just x.
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            batch = next(data_iter)
        job.train_step(step, batch)
    job.finish()


def _save_head(head, optimizer, path, step, best_loss, best_loss_step,
               encoder_source):
    """Head weights, optimizer companion, and the encoder-source marker.

    The marker (#393) travels with every checkpoint so a head trained on the
    EMA teacher can never be evaluated through the student encoder. The two
    .pth files go through ``save_atomic``: queue.sh (#425) takes a job with
    a ``*_final.pth`` as trained, so a crash must not cut that file.
    """
    save_atomic(head.state_dict(), path)
    _save_optim_meta(optimizer, path, step, best_loss, best_loss_step)
    save_encoder_source(path, encoder_source)


def _save_optim_meta(optimizer, model_path, step, best_loss, best_loss_step):
    """Save optimizer state and metadata to companion file."""
    optim_path = model_path.replace(".pth", "_optimizer.pth")
    save_atomic({
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "best_loss": best_loss,
        "best_loss_step": best_loss_step,
    }, optim_path)


if __name__ == "__main__":
    main()
