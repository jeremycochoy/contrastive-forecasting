#!/usr/bin/env python3
"""
Contrastive training with frequency embedding + optional mixup.

Same as experiments/2026-04-27_periodic-synth-mix/scripts/train.py but:
 - backbone receives a learned frequency embedding concat'd per-patch
   (see src/freq_embedding.py + src.models.ConfigurableModel.freq_emb_dim)
 - optional mixup augmentation: with probability --mixup-p, each step
   linearly interpolates two batch items (both X and the freq embedding)

Usage
-----
    # freqemb only, no mixup
    python experiments/2026-04-27_freq-embedding/scripts/train.py \
        --device cuda --run-name freqemb_mix --total-steps 30000 \
        --batch-size 24 --lr 1e-4 --weight-decay 0.1 --save-dir checkpoints \
        --hf-repo jeremycochoy/contrastive-training-base-bundles \
        --hf-path base_mixed_v1 --mix-ratio 0.5 \
        --freq-emb-dim 3 --mixup-p 0.0

    # freqemb + mixup
    python experiments/2026-04-27_freq-embedding/scripts/train.py \
        --run-name freqemb_mixup_mix --freq-emb-dim 3 --mixup-p 0.3 \
        ... other args same as above ...
"""

import argparse
import csv
import functools
import math
import os
import shlex
import sys
import time
import torch
import torch.optim as optim
from types import SimpleNamespace

from src.models import (SCHEDULE_SHAPES, ConfigurableModel, compute_metrics,
                        count_parameters, ema_tau_at_step,
                        generate_random_batch, linear_schedule_at_step)
from src.blocks import ATTN_AMP_DIAG
from src.mup import (depth_lr_mults, init_groups, mup_attention_, mup_depth_,
                     mup_init_, mup_param_groups, parameter_rules,
                     summary as mup_summary)
from src.dataloader import (
    create_mixed_periodic_dataloader,
    create_mixed_composite_dataloader,
    create_mixed_forked_arma_dataloader,
    create_hf_dataloader,
    step_rows,
)
from src.loss import (contrastive_latent_loss, rep_only_term,
                      grid_pred_term, pred_term, cpc_infonce_aux_loss,
                      cpc_infonce_all_loss, align_loss, align_moco_loss,
                      sigreg_loss, ALIGN_LOSS_KINDS, JOINT_TEACHER_SHAPE,
                      joint_teacher_term)
from src.checkpoint import (gru_input_bound_of, load_training_state,
                            save_training_state)
from src.dist_utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    gather_latent,
    gather_latents,
    gather_mask,
    average_gradients,
    broadcast_module,
)
from src.metrics import (
    q_random,
    q_naive_latent,
    dim_usage,
    drift_pair,
    rollout_cos_error,
    u_batchtime,
    retrieval_auc_topk,
)
from src.freq_embedding import FREQ_VOCABS
from src.nan_debug import EXIT_CODE as NAN_DEBUG_EXIT, NanDebug
from src.nan_skip import (MAX_SKIPPED_IN_A_ROW, SpikeGuard, find_culprits,
                          is_finite_step, restore_rng, rng_state,
                          search_order, total_grad_norm, weights_are_finite)
from src.norm import patch_padding, start_window_anchors, zero_union_padding
from src.forecasting_head import (QUANTILE_LEVELS,
                                  diagnostic_rows,
                                  extract_encoder_latents,
                                  extract_teacher_encoder_latents,
                                  drop_far_windows,
                                  mean_std_inputs,
                                  window_max_z,
                                  multi_patch_value_objective,
                                  patch_size_groups,
                                  rollout_forecaster_latents,
                                  ROLLOUT_FEEDBACKS,
                                  value_space_objective,
                                  window_latent_norm)
from src.patch_size import check_patch_sizes, draw_patch_sizes

# -- Tiny architecture (identical to v3c) -----------------------------------
# C and T_raw can be overridden at runtime via --n-channels / --t-raw to
# accommodate datasets shaped differently from the standard
# (T_raw=1024, C=4) bundles — for example exp_realonly_4096_2arm trains at
# (T_raw=4096, C=1) on jeremycochoy/gift-pretrain-small-4096.
MODEL_CONFIG = dict(
    C=4, H=512, W=16,
    encoder_type="gru", num_layers=6, nhead=8,
    ffn_mult=4.0, activation="gelu", depthwise_conv=3, dropout=0.1,
)

LOSS_SPEC = SimpleNamespace(train_configuration={
    "contrastive_divergence_temperature": 0.07,
    "contrastive_latent_noise": None,
    "loss_shape": "cosine_similarity_batch_no_time_neg",
    "contrastive_latent_delay": 0,
})
CLD = LOSS_SPEC.train_configuration["contrastive_latent_delay"] + 1

# The loss shapes that read `rep_loss_weight` (#382, #409). Every other shape
# ignores it, so a decay schedule on one of those would move nothing.
REP_WEIGHT_SHAPES = ("cosine_similarity_batch_split_pred_rep",
                     "cosine_similarity_batch_rep_only")

# The main shapes that take a row mask (#419, #412): no padded position and
# no inert row enters their terms.
SPLIT_SHAPE = "cosine_similarity_batch_split_pred_rep"
ROW_MASK_SHAPES = ("cosine_similarity_batch_rep_only", SPLIT_SHAPE,
                   JOINT_TEACHER_SHAPE)

T_RAW = 1024  # Default. Overridden by --t-raw CLI flag.


def sigreg_scale_arg(text):
    """--sigreg-latent-scale: a number, or inv_sqrt_d for 1/sqrt(K) of each latent."""
    return text if text == "inv_sqrt_d" else float(text)


def rollout_distances_arg(text):
    """--train-rollout-distances: the comma-separated distances as a sorted
    list of unique ints. ``resolve_rollout_distances`` checks the values."""
    try:
        return sorted({int(word) for word in text.split(",")})
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of integers, for "
            "example 1,2,4,8") from None


def build_parser():
    p = argparse.ArgumentParser(description="Contrastive + freq embedding training")
    p.add_argument("--device", default="cuda")
    p.add_argument("--total-steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-4)
    # A single cosine anneal (#414). Every rate this card tried holds a
    # floor at a different step: 5.6e-4 at 40,000 steps, 5.6e-5 at 240,000,
    # 5.6e-6 past 500,000. One schedule can follow that envelope.
    p.add_argument("--lr-final", type=float, default=None,
                   help="End rate of a single cosine anneal from --lr. "
                        "Omit it for a constant rate.")
    p.add_argument("--lr-cosine-steps", type=int, default=0,
                   help="Length of the anneal in steps. 0 takes "
                        "--total-steps. The rate holds at --lr-final "
                        "after it, so a second pass stays at the floor.")
    # The Moirai schedule (#415): a linear warmup, then the cosine anneal.
    p.add_argument("--lr-warmup-steps", type=int, default=0,
                   help="Linear warmup from 0 to --lr over this many steps. "
                        "The cosine anneal then runs from --lr to "
                        "--lr-final and ends at --lr-cosine-steps. Needs "
                        "--lr-final. 0 means no warmup.")
    # #412ow2: the warmup leads into a straight line down to --lr-final.
    p.add_argument("--lr-decay-shape",
                   choices=("cosine", "linear", "exponential", "sqrt"),
                   default="cosine",
                   help="Shape of the anneal from --lr to --lr-final: the "
                        "cosine, or a straight line. The rate holds at "
                        "--lr-final after it in both shapes. 'exponential' "
                        "halves the rate every --lr-half-life steps from "
                        "the start of the anneal: --lr x 0.5^((step - "
                        "start) / half-life), the decay of the WSD "
                        "schedule of MiniCPM (arXiv 2404.06395, section "
                        "6.2: half-life 5000 steps). It never goes below "
                        "--lr-final and has no end step. 'sqrt' is the "
                        "1-sqrt anneal (Hägele and others 2024, arXiv "
                        "2405.18392): --lr-final + (--lr - --lr-final) x "
                        "(1 - sqrt(t / T)). t is the steps since the start "
                        "of the anneal. T is the steps from the start of "
                        "the anneal to its end (--lr-cosine-steps, else "
                        "--total-steps). The rate holds at --lr-final "
                        "after it.")
    # The cooldown of a constant-rate run (the decay of a WSD schedule):
    # resume from a save and anneal from there to the end of the run.
    p.add_argument("--lr-decay-start", type=int, default=0,
                   help="Step where the anneal starts. The rate holds at "
                        "--lr until this step (the stable phase of a WSD "
                        "schedule), so a run resumed from a constant-rate "
                        "save at this step anneals from its own rate. "
                        "Needs --lr-final. 0 (default): the anneal starts "
                        "after the warmup.")
    p.add_argument("--lr-half-life", type=int, default=0,
                   help="Half-life in steps of the exponential anneal. "
                        "Needs --lr-decay-shape exponential, which needs "
                        "it.")
    # Optimizer hyperparams. --adam-beta1/2 keep torch.optim.AdamW defaults
    # so prior runs that omitted them reproduce bit-identically.
    # MOIRAI Aksu and others recipe: lr=1e-3, weight_decay=0.1, betas=(0.9, 0.98).
    # --weight-decay is intentionally REQUIRED (no default): a silent 0.01
    # default previously let runs inherit the wrong decay by accident.
    # Forcing an explicit value makes every (re)training state its decay on
    # the command line — use 0.1 for new trainings.
    p.add_argument("--weight-decay", type=float, required=True,
                   help="AdamW weight decay. REQUIRED — pass it explicitly so "
                        "a run can never silently inherit a wrong value. Use "
                        "0.1 for new trainings (MOIRAI recipe).")
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--run-name", default="freqemb")
    p.add_argument("--resume", default=None)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--extra-save-steps", default=None,
                   help="Comma-separated list of extra step counts at which "
                        "to snapshot on top of --save-every (e.g. "
                        "'2500,25000' when the base cadence is 10000 but "
                        "downstream eval needs off-cadence cells).")
    p.add_argument("--traj-save-every", type=int, default=0,
                   help="If > 0, also write a fine-grained trajectory "
                        "checkpoint every N steps as "
                        "`<run>_step<STEP>.pth`. Separate cadence from "
                        "--save-every: the coarse `<run>_<K>k.pth` files "
                        "are still emitted. Use for sub-1000-step "
                        "trajectories where the coarse `step // 1000` "
                        "naming collides. Default 0 = off.")
    # Latent-drift probe (#XXX). Fixed synthetic probe batch, no-grad
    # forward every N steps, dumps drift_cos / drift_cos_aligned /
    # rot_gap / cka between the current h_t and (a) the previous probe
    # and (b) the initial probe. Rank-0 only. CSV goes to
    # `<save_dir>/<run_name>_latent_drift.csv`. Default on — probe cost
    # is one no-grad forward per cadence step (≪ 1 s per probe at the
    # #374 arch), so leaving it on for every future run gives us "free"
    # drift curves.
    p.add_argument("--latent-drift-probe",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="Track h_t drift on a fixed probe batch. "
                        "Writes <run>_latent_drift.csv. Default on. "
                        "Pass --no-latent-drift-probe to disable.")
    p.add_argument("--latent-drift-probe-every", type=int, default=0,
                   help="Probe cadence in steps. 0 (default) = mirror "
                        "--save-every so probes coincide with snapshots.")
    p.add_argument("--latent-drift-probe-batch-size", type=int, default=64,
                   help="Probe batch (fixed ARMA draw). Kept small — the "
                        "metric is the geometry of h_t, not throughput.")
    p.add_argument("--latent-drift-probe-seed", type=int, default=20260722,
                   help="Seed for the fixed ARMA probe batch. Held "
                        "constant across a run so every probe sees the "
                        "same input; change it to check probe-noise "
                        "sensitivity.")
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--hf-path", default=None)
    # #419: every series of Salesforce/GiftEvalPretrain, streamed by range.
    p.add_argument("--gift-pretrain", action="store_true",
                   help="Train the real rows on every series of "
                        "Salesforce/GiftEvalPretrain, sampled as uni2ts "
                        "pretrains Moirai 1.0 (src/gift_pretrain.py), in "
                        "place of --hf-repo/--hf-path. A window is 1,024 "
                        "values; a shorter series is padded with zeros on "
                        "the left, and the EWMA normaliser takes its "
                        "statistics from the real values only. Each window "
                        "carries its source's frequency and seasonality id.")
    p.add_argument("--gift-pretrain-index", default=None,
                   help="The record-batch index. Default: "
                        "src/gift_pretrain_index.json.gz.")
    p.add_argument("--gift-pretrain-root", default=None,
                   help="A local copy of the dataset repository to read "
                        "instead of Hugging Face (tests).")
    p.add_argument("--split", default="train")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mix-ratio", type=float, default=0.5)
    p.add_argument("--crossfade-ratio", type=float, default=0.0,
                   help="Fraction of the batch built as regime-crossfade rows "
                        "(#325): a monotone blend of two distinct real windows "
                        "from the step's real sub-batch. Stacks with --mix-ratio "
                        "(forked-arma); real fraction = 1 - mix_ratio - "
                        "crossfade_ratio. Needs --synth-kind forked-arma, or "
                        "--synth-kind composite with --crossfade-parents all.")
    p.add_argument("--crossfade-parents", choices=("real", "all"),
                   default="real",
                   help="The rows that a --crossfade-ratio row blends. 'real' "
                        "(default): 2 real rows, with --synth-kind "
                        "forked-arma. 'all' (#489): 2 rows of the real rows "
                        "and the composite rows of the step, with "
                        "--synth-kind composite. This is the data mix of the "
                        "Timestral composite run. The composite rows then "
                        "have the length of the real windows, their trend "
                        "slope follows this length, and a resumed leg draws "
                        "new synthetic rows.")
    p.add_argument("--crossfade-triplets", type=int, default=0,
                   help="Number of explicit (A_norm, B_norm, C) crossfade "
                        "triplets in the batch (#328): both z-normalised parents "
                        "plus their monotone blend, 3 rows per triplet. They count "
                        "in --batch-size: the loader samples 3*crossfade_triplets "
                        "fewer rows, so a step holds batch_size rows. Drawn from "
                        "the real sub-batch; complements --crossfade-ratio (which "
                        "adds C-only rows).")
    p.add_argument("--crossfade-triplets-on-top", action="store_true",
                   help="Count the --crossfade-triplets rows on top of "
                        "--batch-size, as the older runs did: a step then holds "
                        "batch_size + 3*crossfade_triplets rows.")
    p.add_argument("--synth-seed", type=int, default=None)
    p.add_argument("--t-raw", type=int, default=T_RAW,
                   help="Raw window length (T) per sample. Default 1024 "
                        "(matches the standard contrastive-training bundles); "
                        "set to 4096 for gift-pretrain-small-4096.")
    p.add_argument("--n-channels", type=int, default=MODEL_CONFIG["C"],
                   help="Number of input channels (C). Default 4 (matches "
                        "base_mixed_v1 4-channel stack); set to 1 for "
                        "single-channel datasets like gift-pretrain-small-4096.")
    p.add_argument("--d-model", type=int, default=MODEL_CONFIG["H"],
                   help="Hidden / embedding dimension (H). Default 512 "
                        "(Tiny). Use 384 for the smaller-arch sweep arms.")
    p.add_argument("--n-heads", type=int, default=MODEL_CONFIG["nhead"],
                   help="Number of attention heads. Default 8 (Tiny). "
                        "Use 6 for the H=384 smaller-arch arms.")
    p.add_argument("--mup-base-d-model", type=int, default=None,
                   help="muP (src/mup.py, Tensor Programs V): the base width. "
                        "Default: off. The base model has the flags of this run "
                        "at this --d-model. At the base width the run is the run "
                        "without muP (PyTorch default init, one learning rate). "
                        "At another width, a weight whose fan_in and fan_out both "
                        "scale trains at --lr x base / d_model and --weight-decay "
                        "x d_model / base, and the attention logits read "
                        "sqrt(base d_head) / d_head. Needs --qk-norm when d_head "
                        "changes.")
    p.add_argument("--mup-base-n-heads", type=int, default=None,
                   help="muP: the number of heads of the base model. Default: "
                        "--n-heads, so d_head scales with the width.")
    for group, which in (("input", "the first layer: the projections of the patch "
                                   "encoders into the width (proj, skip)"),
                         ("hidden", "a weight whose fan_in and fan_out both scale "
                                    "(attention, FFN, channel mixing), except the output layers"),
                         ("output", "the output layers: the attention output projection "
                                    "and the second FFN weight of the last layer of the "
                                    "encoder and of the forecaster, and a value head. 0 "
                                    "sets them to 0 (Appendix D.2)")):
        p.add_argument(f"--mup-init-{group}", type=float, default=1.0,
                       help=f"muP: multiplies the init of each {group} weight: "
                            f"{which}. Default 1 (the muP init). Needs "
                            "--mup-base-d-model.")
    p.add_argument("--mup-attn-mult", type=float, default=1.0,
                   help="muP: multiplies the attention logit scale (alpha_attn of "
                        "Tensor Programs V, Appendix B.1). Default 1. Needs "
                        "--mup-base-d-model and --qk-norm.")
    p.add_argument("--mup-base-num-layers", type=int, default=None,
                   help="muP depth rule: the base count of forecaster layers "
                        "(--num-layers). Default: --num-layers (no depth change). "
                        "With m_L = num_layers / base, each residual branch of a "
                        "forecaster layer is multiplied by m_L^(-alpha). Needs "
                        "--mup-base-d-model.")
    p.add_argument("--mup-base-num-encoder-layers", type=int, default=None,
                   help="muP depth rule: the base count of encoder layers, as "
                        "--mup-base-num-layers for the encoder stack.")
    p.add_argument("--mup-depth-alpha", type=float, default=1.0,
                   help="muP depth rule: alpha in [0.5, 1]. 1 (default): "
                        "CompleteP, the branches only. 0.5: the Depth-muP of "
                        "Tensor Programs VI, also lr x m_L^-0.5 for the layers "
                        "of a deeper stack.")
    p.add_argument("--num-layers", type=int, default=MODEL_CONFIG["num_layers"],
                   help="Number of encoder layers. Default 6.")
    p.add_argument("--forecaster-d-model", type=int, default=None,
                   help="Width of the FORECASTER stack only (the decoder "
                        "side after the encoder boundary, i.e. "
                        "TransformerBlock.layers). When unset, inherits "
                        "--d-model (legacy: forecaster runs at the encoder's "
                        "width). Set smaller (e.g. 128) to add a JEPA "
                        "Linear bottleneck around the forecaster: encoder "
                        "output is projected H -> forecaster_d_model, the "
                        "1L (or NL) forecaster runs at the smaller width, "
                        "then projected back to H for the contrastive loss "
                        "in the encoder's d_model space. Encoder stack and "
                        "x_original (loss target) keep --d-model untouched.")
    p.add_argument("--forecaster-n-heads", type=int, default=None,
                   help="Number of attention heads in the forecaster stack. "
                        "When unset, inherits --n-heads. Required to satisfy "
                        "forecaster-d-model %% forecaster-n-heads == 0. "
                        "v13 default: --forecaster-d-model 128 "
                        "--forecaster-n-heads 4 (4 heads x 32 dim/head).")
    p.add_argument("--forecaster-kind", default="transformer",
                   choices=["transformer", "cpc", "linear_cpc"],
                   help="Forecaster variant (#316). 'transformer' (default) "
                        "is the legacy single causal forecaster (optionally "
                        "bottlenecked via --forecaster-d-model). 'cpc' uses "
                        "--cpc-k-steps independent forecaster heads, each "
                        "ARCHITECTURALLY IDENTICAL to the transformer "
                        "forecaster (down -> causal transformer -> up, same "
                        "--forecaster-d-model/-n-heads bottleneck), with head k "
                        "forecasting the encoder latent k steps ahead (h_{t+k}); "
                        "requires --loss-shape cpc_multistep. At k=1 it is "
                        "byte-identical to the transformer forecaster, so only "
                        "the number of forecast steps differs.")
    p.add_argument("--cpc-k-steps", type=int, default=12,
                   help="CPC forecast horizon K (number of transformer-1L "
                        "forecaster heads) when --forecaster-kind cpc. Default "
                        "12 (van den Oord et al. 2018). No-op otherwise.")
    p.add_argument("--num-encoder-layers", type=int, default=0,
                   help="Number of causal transformer-encoder layers inserted "
                        "between the patch encoder and the forecaster. "
                        "Default 0 = baseline (no pre-forecaster encoder). "
                        "Encoder output is the contrastive target (x_original).")
    p.add_argument("--encoder-dropkey", type=float, default=0.0,
                   help="Per-step DropKey probability on the encoder layers' "
                        "below-diagonal attention entries. 0.0 (default) = "
                        "pure causal. e.g. 0.3 drops 30%% of past-key edges "
                        "per layer per step. Forecaster mask is unaffected.")
    p.add_argument("--encoder-dropkey-share-heads", action="store_true",
                   help="If set, the per-step dropkey mask is shared across "
                        "all heads of a given (batch_row, layer). Default "
                        "False = independent per (batch_row, head). "
                        "Tying heads drops variance by ~num_heads× and "
                        "prevents heads from cooperating to count positions.")
    p.add_argument("--encoder-dropkey-share-layers", action="store_true",
                   help="If set, the per-step dropkey mask is drawn ONCE and "
                        "reused for ALL encoder layers in the current forward "
                        "pass. Default False = independent per-layer draw. "
                        "Combined with --encoder-dropkey-share-heads, only the "
                        "(batch_row, step) axes carry randomness. Makes a "
                        "given token either fully visible across all layers "
                        "(prob 1-p) or fully blocked across all layers (prob "
                        "p) — much harder for a position counter to recover "
                        "than the layer-independent case where the union of "
                        "visible-at-some-layer is large.")
    p.add_argument("--dropout", type=float, default=MODEL_CONFIG["dropout"],
                   help="The dropout of the blocks of the encoder and of the "
                        "forecaster (#482): on the attention weights, on the "
                        "attention output, in the hidden layer of the "
                        "feed-forward network and on its output. Default "
                        "0.1, the value of every earlier run. 0 removes "
                        "it. DropKey (--encoder-dropkey) is a separate "
                        "flag.")
    p.add_argument("--encoder-type", default=MODEL_CONFIG["encoder_type"],
                   choices=["mlp", "mlp_wide", "residual_silu", "gru", "conv",
                            "transformer", "timesfm"],
                   help="Patch encoder type. Default 'gru' (matches all backbone-beta runs). "
                        "'timesfm' is the residual block of TimesFM: an MLP "
                        "of the patch vector plus a linear map, with no "
                        "layer normalisation (#482). "
                        "'transformer' replaces GRU+skip with a small decoder-only "
                        "causal transformer (Linear(W'->H) + N layers attending over T).")
    p.add_argument("--enc-num-layers", type=int, default=4,
                   help="encoder-transformer: number of layers. Default 4.")
    p.add_argument("--enc-nhead", type=int, default=6,
                   help="encoder-transformer: attention heads. Default 6 "
                        "(head_dim=64 with H=384).")
    p.add_argument("--enc-ffn-mult", type=float, default=4.0,
                   help="encoder-transformer: FFN expansion factor. Default 4.0 "
                        "(matches the backbone's ffn_mult).")
    p.add_argument("--enc-dropout", type=float, default=0.0,
                   help="encoder-transformer: dropout. Default 0.0.")
    p.add_argument("--enc-depthwise-conv", type=int, default=3,
                   help="encoder-transformer: depthwise causal conv kernel "
                        "size. Default 3 (matches backbone). 0 disables it "
                        "(closer to a pure-residual highway at init).")
    p.add_argument("--enc-chunk-size", type=int, default=8192,
                   help="encoder-transformer: chunk size along the B*T*C "
                        "axis. With B=256, T=256, C=1 the encoder sees "
                        "65k length-22 sequences in parallel — chunking is "
                        "needed to fit in 24 GB. Default 8192. 0 disables.")
    p.add_argument("--enc-no-grad-ckpt", action="store_true",
                   help="encoder-transformer: disable activation "
                        "checkpointing on encoder layers. Default uses "
                        "checkpointing — costs ~30%% extra compute, saves "
                        "the FFN intermediates from being kept for backward.")
    p.add_argument("--residual-dtype", choices=["fp32", "fp16", "bf16"],
                   default="fp32",
                   help="Dtype of the residual stream + LayerNorm + depthwise "
                        "conv. Outer-most precision. fp32 is the safe default. "
                        "fp16/bf16 enable mixed precision but bf16 is unstable "
                        "for our high-aligned-cos-sim regime.")
    p.add_argument("--attn-dtype", choices=["fp32", "fp16", "bf16"],
                   default="fp32",
                   help="Dtype for SA block matmuls (Q/K/V proj, scores, "
                        "softmax, output proj). Independent of residual-dtype. "
                        "If different, output is cast back to residual-dtype "
                        "before the residual ADD.")
    p.add_argument("--ffn-dtype", choices=["fp32", "fp16", "bf16"],
                   default="fp32",
                   help="Dtype for FFN block (x4 expansion + projection). "
                        "Same rules as --attn-dtype.")
    p.add_argument("--conv-dtype", choices=["fp32", "fp16", "bf16"],
                   default=None,
                   help="Dtype for the depthwise causal conv. Independent "
                        "of --residual-dtype (same cast-back rules as "
                        "--attn-dtype). Default None = inherit "
                        "--residual-dtype, which is byte-identical to the "
                        "pre-conv_dtype behaviour (conv ran under the "
                        "residual-stream autocast) for every existing run / "
                        "checkpoint, including the historical residual="
                        "fp16/bf16 arms. Set bf16 to run conv in bf16 while "
                        "keeping the residual stream fp32.")
    p.add_argument("--patch-emb-dtype", choices=["fp32", "fp16", "bf16"],
                   default="fp32",
                   help="Dtype for the input pipeline: RevEWMNorm + patch "
                        "encoder (GRU). Default fp32 (safe — RevEWMNorm still "
                        "uses fp64 internal stats; only its output cast and "
                        "GRU compute follow this dtype). Set fp16 for max "
                        "speedup; revert to fp32 if training diverges.")
    p.add_argument("--depthwise-conv", type=int, default=3,
                   help="Kernel size of the per-layer depthwise causal conv "
                        "in the NEW (proper, Conformer-style) placement: "
                        "y = conv(x); x = x_res + sa(norm1(y)). Residual stream "
                        "stays clean. Default 3. Set 0 to disable. "
                        "Mutually exclusive with --deprecated-depthwise-conv.")
    p.add_argument("--deprecated-depthwise-conv", type=int, default=0,
                   help="Kernel size of the LEGACY in-place depthwise conv on "
                        "the residual stream (x = conv(x); x = x + sa(norm1(x))). "
                        "Use only when resuming a checkpoint that was trained "
                        "with this placement (all prior runs in this repo). "
                        "Default 0 = off. Mutually exclusive with --depthwise-conv.")
    p.add_argument("--log-attn-amplitude", action="store_true",
                   help="Diagnostic: every --log-attn-amplitude-every steps, "
                        "record per transformer layer the max-abs of the "
                        "pre-softmax QK^T logits, the SA-block input, the "
                        "SA-block output, and the residual stream, to a "
                        "sidecar CSV <save_dir>/<run_name>_attn_amplitude.csv. "
                        "Default off = strict no-op (zero overhead, training "
                        "math byte-identical). Used to diagnose the fresh-init "
                        "all-fp16 divergence (v11/v11b/v18/v19): does QK^T "
                        "grow past the fp16 65504 ceiling near divergence?")
    p.add_argument("--log-attn-amplitude-every", type=int, default=200,
                   help="Step interval for --log-attn-amplitude sampling. "
                        "Default 200. Only meaningful with "
                        "--log-attn-amplitude.")
    p.add_argument("--qk-norm", action="store_true",
                   help="QK-norm (PaLM/Gemma/ViT-22B): RMSNorm on Q and K per "
                        "head before the attention dot-product, to bound the "
                        "pre-softmax logits independently of q/k projection "
                        "weight magnitude. Default off = byte-identical to the "
                        "nn.MultiheadAttention path. On = an SDPA forward reusing "
                        "the same projection weights + q/k RMSNorm (same fused "
                        "kernel, ~no perf cost). Targets the batch-1024 "
                        "activation-amplitude divergence (#322).")
    p.add_argument("--attn-out-norm", action="store_true",
                   help="Sandwich norm on the ATTENTION OUTPUT only (Gemma2-style "
                        "post-sublayer RMSNorm on sa_out before the residual add). "
                        "Bounds sa_out — #322's residual-runaway driver — regardless "
                        "of V/out_proj magnitude. Attention only (FFN output does not "
                        "grow, measured). Off = byte-identical.")
    p.add_argument("--tau", type=float, default=None,
                   help="Contrastive temperature. None = use the LOSS_SPEC "
                        "default (0.07). Used by 2026-05-02_exp_realonly_4096_smaller_tau_sweep.")
    p.add_argument("--tau-rep", type=float, default=None,
                   help="Separate temperature for the L_rep term of split "
                        "loss shapes (#379 tau_rep=1.0 arms). When unset "
                        "(default) both L_pred and L_rep share --tau — "
                        "byte-for-byte identical to the historical objective. "
                        "When set, L_pred keeps --tau and L_rep (the "
                        "h-anchored family aggregate) uses --tau-rep. "
                        "Only meaningful for loss_shape in "
                        "{cosine_similarity_batch_split_pred_rep, "
                        "cosine_similarity_batch_rep_only}; ignored elsewhere.")
    p.add_argument("--learnable-tau", action="store_true",
                   help="CLIP-style learnable τ (#28). Adds log_inv_tau as "
                        "an nn.Parameter on the model; loss uses τ = "
                        "exp(-log_inv_tau). Init from --tau (default 0.07). "
                        "After each optimizer.step, log_inv_tau is clamped "
                        "to [0, log(100)] so τ ∈ [0.01, 1.0].")
    # Freq embedding
    p.add_argument("--seasonality-emb-dim", type=int, default=0,
                   help="Seasonality embedding dim (0 = disabled).")
    p.add_argument("--freq-emb-dim", type=int, default=3,
                   help="Frequency embedding dimension (0 disables it).")
    p.add_argument("--zero-time-scale-embedding", action="store_true",
                   help="The frequency and seasonality embeddings stay at 0 "
                        "and do not train (#482), so the model reads no time "
                        "scale. The tables keep their shapes in the model "
                        "and in the checkpoint, so the forecast heads load "
                        "the backbone as before, and the mixup runs as "
                        "before. Needs --freq-emb-dim or "
                        "--seasonality-emb-dim above 0. Default off.")
    p.add_argument("--freq-vocab", default="v1", choices=["v1", "v2"],
                   help="Frequency classes (#419). v1: the 10 classes up to "
                        "weekly. v2 keeps them at their ids and adds every "
                        "other frequency of GiftEvalPretrain and GIFT-Eval "
                        "(src/freq_embedding.py). The checkpoint records it "
                        "as the row count of its frequency embedding.")
    # Mixup on (X, freq)
    p.add_argument("--mixup-p", type=float, default=0.0,
                   help="Probability of applying mixup at each step. 0 disables.")
    p.add_argument("--mixup-alpha", type=float, default=0.2,
                   help="Beta(alpha, alpha) parameter for mixup lambda.")
    p.add_argument("--rev-norm-kind", default="ewma",
                   choices=["ewma", "revin", "meanstd", "none"],
                   help="Reversible normalization variant. 'ewma' = "
                        "RevEWMNorm(span=32) (default); 'revin' = standard "
                        "single-instance z-score; 'meanstd' = the mean/std "
                        "scaling of Moirai 1.0 (#421): one loc and one scale "
                        "per window, from the observed values before a split "
                        "drawn as uni2ts MaskedPrediction draws it. The "
                        "value-space objective counts the values after the "
                        "split only; the contrastive objective (#412) keeps "
                        "every real position, and needs terms that take a "
                        "row mask (the rep_only and split_pred_rep shapes "
                        "and their add-ons). 'none' to disable.")
    p.add_argument("--meanstd-z-max", type=float, default=100.0,
                   help="With --rev-norm-kind meanstd (#421): drop from the "
                        "batch each window whose target part lies more than "
                        "this many scales from its context loc (max |z|), as "
                        "Moirai 2.0 filters its samples (arXiv 2511.11698, "
                        "Sec. 3). A dropped window adds no loss term, and "
                        "none of its values reaches the model. The default, "
                        "100, keeps 99.2%% of the GiftEvalPretrain windows "
                        "(reports/2026-09-28_meanstd_z). 0 turns it off.")
    p.add_argument("--meanstd-no-leak", action="store_true",
                   help="With --rev-norm-kind meanstd and the contrastive "
                        "objective: instance normalisation with no target "
                        "leak (#482, #475). Each window draws a context of "
                        "1 patch to half of its whole real patches, in "
                        "place of the uni2ts split. One mean and one "
                        "standard deviation over the context normalise the "
                        "whole window, and every term (L_align at each "
                        "distance, L_rep with its keys, SIGReg) keeps only "
                        "the anchors whose next patch starts after the "
                        "context. A window with fewer than two whole "
                        "patches of real values has no target after its "
                        "context, and no term reads it. The checkpoint and "
                        "the eval are those of "
                        "meanstd. Set --meanstd-z-max 0 for no window "
                        "filter. Default off.")
    p.add_argument("--skip-nan-samples", action="store_true",
                   help="With --value-space-objective (#421), or a "
                        "contrastive objective whose terms take a row mask "
                        "(#412): when a step "
                        "gives a non-finite loss or gradient, find the rows "
                        "that cause it by bisection, drop only them, and "
                        "take the step on the other rows (src/nan_skip.py). "
                        "Every pass restores the random state of the first, "
                        "so each row draws the same split, patch size, mixup, "
                        "dropout and DropKey masks. The search always ends: "
                        "a fault that needs two rows drops one of them, and "
                        "the step is skipped only when every row is bad. A "
                        "contrastive row leaves every term: it reads zeros "
                        "and counts as padding, as an anchor, a key, a "
                        "positive and a sample of SIGReg. The "
                        "losses CSV logs the dropped rows (nan_dropped, -1 "
                        "for a skipped step) and the gradient norm before "
                        "the clip (grad_norm), and each dropped row is "
                        "written to <run>_nan_rows_<step>.pt. Default off.")
    p.add_argument("--patch-rms-weight", type=float, default=0.0,
                   help="With --value-space-objective, --multi-patch-sizes "
                        "and the GRU encoder (#421): adds this weight times "
                        "the mean over the real patches of (RMS(v) - 1)^2, "
                        "where v is the vector each patch encoder feeds its "
                        "LayerNorm (the projection of the GRU state plus the "
                        "skip of the patch). The owner asked for a small term "
                        "that keeps it near the unit scale. The losses CSV "
                        "logs the mean RMS (patch_rms). 0 (the default) "
                        "turns it off.")
    p.add_argument("--skip-spike-samples", type=float, default=0.0,
                   help="With --skip-nan-samples and a factor k > 0 (#421): "
                        "a step whose gradient norm before the clip is above "
                        "k times the median of the last 200 steps drops the "
                        "rows that cause it, found by the same search. Until "
                        "the guard holds 50 norms, as after a resume, the "
                        "clip norm stands for the median. A "
                        "pass with n of the B rows active compares its norm "
                        "with k * median * sqrt(B / n). The losses CSV logs "
                        "the rows (spike_dropped), and each dropped row is "
                        "written to <run>_spike_rows_<step>.pt. 0 (the "
                        "default) turns it off.")
    p.add_argument("--gru-input-bound", type=float, default=0.0,
                   help="With c > 0 the GRU patch encoders read c*tanh(x/c) "
                        "in place of the raw patch values x, and their skip "
                        "layer keeps x (#421). On patches with values above "
                        "about 20, the size-128 GRU of the #421z run "
                        "multiplied the gradient by 1e7 to 1e13 in its "
                        "backward pass, and the rollout compounded it to "
                        "1e21. With inputs within 12 its gain stayed below "
                        "0.5. The checkpoint records c. 0 (default): the "
                        "raw values, as before.")
    p.add_argument("--rev-norm-span", type=int, default=32,
                   help="Span parameter for RevEWMNorm (ignored unless "
                        "--rev-norm-kind=ewma). Default 32 matches the "
                        "established baseline; sweep larger spans (64/128/256) "
                        "to retain more periodic amplitude.")
    p.add_argument("--patch-stats", default="none",
                   choices=["none", "diff", "raw"],
                   help="Concatenate per-patch RevEWMNorm summary stats to "
                        "the encoder input. 'none' (default) preserves the "
                        "established arms; 'diff' appends scale-free dmean "
                        "(in stdev units) and dlogstd (log ratio); 'raw' is "
                        "the centered mean + log_std ablation.")
    p.add_argument("--loss-shape",
                   default="cosine_similarity_batch_no_time_neg",
                   choices=["cosine_similarity_batch_no_time_neg",
                            "cosine_similarity_batch",
                            "cosine_similarity_batch_square",
                            "cosine_similarity_batch_add_pos_htft",
                            "cosine_similarity_batch_add_pos_htft_add_f_cross_negs",
                            "cosine_similarity_batch_add_f_cross_negs",
                            "cosine_similarity_batch_add_skip_f_negs",
                            "cosine_similarity_batch_add_neg_htft",
                            "cosine_similarity_batch_full_fh_negs",
                            "cosine_similarity_batch_full_hh_negs",
                            "cosine_similarity_batch_full_ff_negs",
                            "cosine_similarity_batch_full_fh_hh_negs",
                            "cosine_similarity_batch_full_hh_ff_negs",
                            "cosine_similarity_batch_full_fh_hh_ff_negs",
                            "cosine_similarity_batch_full_hh_negs_xbfree",
                            "cosine_similarity_batch_full_hh_negs_xshh",
                            "cosine_similarity_batch_full_hh_negs_xshh_allt",
                            "cosine_similarity_batch_split_pred_rep",
                            "cosine_similarity_batch_rep_only",
                            JOINT_TEACHER_SHAPE,
                            "cpc_multistep",
                            "cpc_multistep_cpcnegs",
                            "cosine_similarity",
                            "cosine_similarity_old"],
                   help="Contrastive loss formulation. Default 'no_time_neg' "
                        "matches the established arms. 'cosine_similarity_batch' "
                        "is the paper-described loss with cross-time negatives "
                        "(h[b,t-1,c] <-> h[b,t,c] and cross-channel time terms) "
                        "— re-introduced after being dropped during ARMA-era tuning. "
                        f"'{JOINT_TEACHER_SHAPE}' replaces L_align and L_rep "
                        "with one InfoNCE fraction per rollout depth: the "
                        "forecast pair and the representation pair are both "
                        "in the numerator and in the denominator, and every "
                        "h key and target comes from the EMA teacher "
                        "(docs/joint_teacher_loss.md). "
                        "Only 'cosine_similarity_batch_rep_only', "
                        "'cosine_similarity_batch_split_pred_rep' and "
                        f"'{JOINT_TEACHER_SHAPE}' take a row "
                        "mask, which --gift-pretrain and the contrastive "
                        "objective by row (#419, #412) need.")
    p.add_argument("--pos-in-denominator", action="store_true",
                   help="Train with the normalized-InfoNCE objective: put the "
                        "positive in BOTH numerator and denominator → loss = "
                        "-log(e^pos / (e^pos + Σ e^neg)) ≥ 0 (vs the default "
                        "negatives-only -log(e^pos / Σ e^neg), unbounded / can "
                        "go negative). Honored by the logsumexp variants "
                        "(cosine_similarity_batch[_no_time_neg/_square/"
                        "_full_fh_negs]); a no-op default keeps every prior "
                        "run's objective unchanged.")
    p.add_argument("--stopgrad-positive-h", action="store_true",
                   help="SimSiam/BYOL-style target stop-grad on the InfoNCE "
                        "positive: sim(sg(h_{t+1}), f_{t+1}) — the encoder "
                        "side of the positive pair is detached everywhere "
                        "that term appears (numerator and, with "
                        "--pos-in-denominator, denominator). Negatives keep "
                        "gradient on h; forward loss value is unchanged. "
                        "Only the xshh_allt loss shape (raises otherwise).")
    p.add_argument("--align-loss-weight", type=float, nargs="?",
                   const=1.0, default=0.0,
                   help="λ for a BYOL/SimSiam alignment term "
                        "λ·(2−2·cos(f_t, sg(h_{t+1}))) added on top of the "
                        "training loss (#309). OPT-IN: omit ⇒ 0.0 (no align "
                        "term, objective unchanged); bare --align-loss-weight "
                        "⇒ 1.0; or pass an explicit λ. A non-saturating "
                        "positive: its per-cosine gradient is a constant −2, "
                        "independent of the negatives, vs the InfoNCE "
                        "positive's −(1−p₊)/τ which fades once the negatives "
                        "separate (p₊→1). Stop-grad on the encoder target. "
                        "Applies to ANY loss_shape.")
    p.add_argument("--align-target", choices=("student", "teacher"),
                   default="student",
                   help="Target of the L_align term (#388, #390). "
                        "'student' (default) is the student's own "
                        "sg(h_{t+1}) — what #382 and #379 trained on. "
                        "'teacher' is the EMA teacher's h_{t+1}, the BYOL "
                        "form L_align was designed for; requires "
                        "--ema-embedding / --ema-encoder. Selects the target "
                        "of the --align-loss-weight term on both of its "
                        "paths: standalone under --no-main-contrastive-loss, "
                        "and as the add-on inside the contrastive loss. "
                        "--align-moco-loss-weight is a separate term with a "
                        "teacher target of its own and is NOT affected.")
    p.add_argument("--align-loss-kind", choices=ALIGN_LOSS_KINDS,
                   default="cosine",
                   help="Form of the L_align term (--align-loss-weight). "
                        "'cosine' (default) is 2 − 2·cos(f_t, sg(h_{t+1})), so "
                        "earlier runs are unchanged. 'l2_raw' is the mean "
                        "square (1/K)·Σ_k (f_k − h_k)² over the K features of "
                        "the raw vectors: f before the latent sphere "
                        "(--latent-sphere) and the target as it is (the EMA "
                        "teacher's h_{t+1} with --align-target teacher), with "
                        "stop-gradient on the target. Each rollout depth j "
                        "(--train-rollout-depth) reads the raw output of depth "
                        "j against the target j + 1 patches ahead. The depths "
                        "reduce by --train-rollout-reduce and the l_align "
                        "column logs the depth-0 value. Needs "
                        "--align-loss-weight.")
    p.add_argument("--align-moco-loss-weight", type=float, nargs="?",
                   const=1.0, default=0.0,
                   help="λ for a MoCo-style InfoNCE alignment (#374 arm 6): "
                        "positive = cos(h_{b,t}, h^T_{b,t}) / τ, denominator = "
                        "LSE over cos(h_{b,t}, h^T_{b',t}) / τ across b'. The "
                        "student encoder is the anchor (gradient flows through "
                        "h); the EMA teacher supplies both the positive and "
                        "the cross-batch keys (gradient blocked by the EMA "
                        "update path). Requires --ema-encoder to be on and "
                        "uses the loop's `tau_tensor` for τ. Applies on top of "
                        "any loss_shape; 0.0 ⇒ off (default).")
    p.add_argument("--subtract-contrastive-floor", action="store_true",
                   help="Re-base the loss by the constant normalized-InfoNCE "
                        "floor log(1+N·e^(−1/τ)) so the logged curve reads ~0 "
                        "at the uniformity floor (#309). Gradient-neutral "
                        "(a constant); needs --pos-in-denominator. N is "
                        "computed from the variant and B/T/C.")
    p.add_argument("--cpc-infonce-weight", type=float, nargs="?",
                   const=1.0, default=0.0,
                   help="λ for the CPC InfoNCE auxiliary term (#344, van den "
                        "Oord et al. 2018, Eq. 4; k=1) ADDED on top of the "
                        "training contrastive loss: predict e_{t+1} from the "
                        "AR context h_t through a new learnable log-bilinear "
                        "W_1, L = −log(e^{e_{t+1}^T W_1 h_t} / Σ_C e^{e_j^T W_1 "
                        "h_t}). NO stop-grad (paper-exact); the unbounded "
                        "bilinear carries the scale (no τ). OPT-IN: omit ⇒ 0.0 "
                        "(no term, W_1 not created, objective unchanged); bare "
                        "--cpc-infonce-weight ⇒ 1.0 (equal weight); or pass an "
                        "explicit λ. Applies to ANY 4-D loss_shape (not the "
                        "cpc_multistep stack). Cross-batch negatives are "
                        "chunked via env CPC_CB_CHUNK (default 256).")
    p.add_argument("--cpc-infonce-negs", choices=["matched", "cross", "all"], default="matched",
                   help="CPC InfoNCE candidate set (#348). 'matched' (default, "
                        "the #344 term): cross-batch at the matched next step "
                        "t+1 + same-sequence other steps. 'cross': van den Oord "
                        "Eq. 4 STRICT — {positive} ∪ every OTHER sequence b'≠b at "
                        "all steps l (marginal/context-independent negatives ⇒ "
                        "Theorem 1 / MI bound holds exactly). 'all': also include "
                        "the same sequence's other steps (literal full batch×time "
                        "grid; correlated negatives ⇒ approximate bound). "
                        "Cross-sequence Gram chunked via env CPC_ALL_CHUNK (8).")
    p.add_argument("--no-main-contrastive-loss", action="store_true",
                   help="Drop the main contrastive loss entirely; train only on "
                        "the auxiliary terms (--cpc-infonce-weight and/or "
                        "--align-loss-weight and/or --sigreg-embedding/-encoding). "
                        "Skips the contrastive_latent_loss call (no xshh_allt Gram "
                        "in the backward), and the align term is then computed "
                        "standalone (same BYOL form, encoder target stop-gradded). "
                        "Use to test whether CPC + a separate forecaster loss beats "
                        "the contrastive objective (#344), or to isolate a single "
                        "auxiliary term (SIGReg / CPC / align) end-to-end (#382). "
                        "The loss_tau_ref diagnostic is still logged as a "
                        "contrastive-reference curve. Requires at least one of "
                        "--cpc-infonce-weight / --align-loss-weight / "
                        "--sigreg-embedding / --sigreg-encoding > 0.")
    p.add_argument("--pred-loss-weight", type=float, default=1.0,
                   help="Scalar weight on L_pred inside the "
                        "cosine_similarity_batch_split_pred_rep shape (#382). "
                        "Default 1.0 = historical objective. Set to 0.0 to "
                        "isolate L_rep (e.g. the 'rep' and 'rep_moco' arms); a "
                        "no-op for every other loss_shape.")
    p.add_argument("--rep-loss-weight", type=float, default=1.0,
                   help="Scalar weight on L_rep, the h-anchored repel term. "
                        "Default 1.0 = historical objective. Set to 0.0 to "
                        "isolate L_pred (e.g. the 'pred' and 'pred_moco' arms). "
                        "Read by --loss-shape "
                        "cosine_similarity_batch_split_pred_rep (#382) and "
                        "cosine_similarity_batch_rep_only (#409), whose whole "
                        "main loss IS L_rep; a no-op for every other "
                        "loss_shape. This is the value at step 0 when "
                        "--rep-loss-weight-end sets a schedule.")
    p.add_argument("--rep-loss-weight-end", type=float, default=None,
                   help="Decay L_rep's weight linearly from --rep-loss-weight "
                        "at step 0 to this value, then hold (#409). Omit "
                        "(default) = the weight is constant, byte-for-byte "
                        "the objective of every run before #409. The ramp "
                        "spans --total-steps unless --rep-loss-weight-ramp-"
                        "steps anchors it. L_rep carries the negatives of "
                        "this objective, so at 0.0 nothing pushes the "
                        "representations apart: watch the `auc` column. "
                        "Refused for a loss_shape that reads no rep weight, "
                        "and refused at 0.0 when the run keeps no other "
                        "gradient-bearing term.")
    p.add_argument("--rep-loss-weight-ramp-steps", type=int, default=None,
                   help="Anchor the --rep-loss-weight-end ramp to a FIXED "
                        "step count instead of --total-steps (#409). The "
                        "weight reaches --rep-loss-weight-end at this step "
                        "and holds there. A ladder resumes each leg with a "
                        "new --total-steps, so without this anchor every leg "
                        "would ramp over its own budget and no two stops "
                        "would sit on one curve. Same contract as "
                        "--ema-tau-ramp-steps.")
    p.add_argument("--value-space-objective", action="store_true",
                   help="Train on the ACTUAL FUTURE VALUES instead of a "
                        "latent contrastive objective (#415). The forecaster "
                        "latent decodes through a value head into the "
                        "quantiles of the next patch, and the loss is the "
                        "pinball term against the values. The rollout then "
                        "runs in VALUE space: --train-rollout-depth j "
                        "re-runs the whole cell on the median forecast of "
                        "depth j-1, and --train-rollout-reduce combines the "
                        "copies as it does for the latent rollout. The body "
                        "and the input head are unchanged; the objective is "
                        "the whole difference. Every flag the run does not "
                        "read is refused when named, whatever its value: "
                        "the contrastive loss and its knobs, the teacher and "
                        "its EMA, SIGReg and the CPC auxiliary. "
                        "VALUE_SPACE_FLAGS lists what the run reads.")
    p.add_argument("--keep-start-window-targets", action="store_true",
                   help="The value objective keeps the targets in the first "
                        "window of the EWMA, as MPE (#421ew) trained before "
                        "289b2fc8. The input before such a target reads its "
                        "values through the start statistics of the EWMA. "
                        "Default: no term reads these targets "
                        "(start_window_anchors). Needs "
                        "--value-space-objective (#462).")
    p.add_argument("--train-rollout-depth", type=int, default=0,
                   help="k — train the COMPOSED forecaster, not just one step "
                        "(#373). Every loss term that ties f to h is duplicated "
                        "at depth j = 1..k, copy j tying f^(j)_t to h_{t+1+j}, "
                        "where f^(j) is the forecaster re-applied to its own "
                        "output j more times (the operator the eval rollout "
                        "composes). --train-rollout-reduce says how the k + 1 "
                        "copies combine; 0 (default) is byte-for-byte today's "
                        "loss under either. Terms that carry no f (L_rep, L_rep_moco, "
                        "align_moco, SIGReg) enter the total once at any k. "
                        "Applies to the main contrastive loss, the standalone "
                        "align term and the CPC InfoNCE auxiliary. Under "
                        "--value-space-objective (#415) the depths compose in "
                        "VALUE space instead: copy j re-runs the whole cell on "
                        "the median forecast of copy j-1 and reads its loss off "
                        "patch t+1+j. Changes the "
                        "training objective only — eval rollout is unaffected. "
                        "Not defined for --forecaster-kind cpc/linear_cpc. "
                        "Refused when NO term of the run ties f to h, since "
                        "every depth would then add exactly zero. Adds "
                        "cos_err_d0..dk to the losses CSV, and the "
                        "unweighted copies l_pred_d0..dk, l_align_d0..dk "
                        "and l_joint_d0..dk of the terms the run builds. "
                        "Full reference: docs/train_rollout_depth.md.")
    p.add_argument("--train-rollout-feedback", choices=list(ROLLOUT_FEEDBACKS),
                   default="normalised",
                   help="How --train-rollout-depth feeds each copy of the "
                        "forecaster back in. 'normalised' (default): its "
                        "direction at the mean norm of the encoder latents "
                        "of the window, as the eval rollout does. L_align is "
                        "a cosine: it trains the direction of f only, and a "
                        "raw f is about 1.45 times longer than an encoder "
                        "latent. 'raw': the copy as it is, as every run "
                        "before this flag. Resume an older run with raw, or "
                        "its objective changes at the resume.")
    p.add_argument("--train-rollout-reduce",
                   choices=["sum", "mean", "halving", "harmonic", "hill"],
                   default="sum",
                   help="How the k + 1 copies of every f-bearing term combine "
                        "(#401). 'sum' (default) is #373's objective: the "
                        "f-side then carries k + 1 times its k = 0 weight "
                        "against the terms that carry no f, which enter once "
                        "at any k. 'mean' divides the copies by k + 1, so the "
                        "f-side holds its k = 0 weight at every depth, and "
                        "the depth changes what the model trains on rather "
                        "than how much the f-side outweighs the rest. The "
                        "mean covers the f-bearing copies only. 'halving' "
                        "adds copy j at the weight 1 / 2^j (1, 1/2, 1/4, 1/8 "
                        "at k = 3), depth 0 included at 1, so the nearest "
                        "depths weigh the most. 'harmonic' adds copy j at the "
                        "weight 1 / (j + 1), so the distance d = j + 1 gets "
                        "1/d (1, 1/2, 1/3, ..., 1/32 at k = 31). 'hill' adds "
                        "copy j at the weight 1 / (1 + (j / s)^p), with s and "
                        "p from --train-rollout-hill-scale and "
                        "--train-rollout-hill-power: 1 at depth 0, 1/2 at "
                        "depth s. At k = 0 "
                        "there is one copy and the five agree exactly, so "
                        "every published run reproduces under each. "
                        "docs/train_rollout_depth.md.")
    p.add_argument("--train-rollout-hill-scale", type=float, default=None,
                   help="s of --train-rollout-reduce hill, a number above 0: "
                        "the depth j whose copy gets the weight 1/2. "
                        "Required with hill, refused with any other "
                        "reduction. docs/train_rollout_depth.md.")
    p.add_argument("--train-rollout-hill-power", type=float, default=None,
                   help="p of --train-rollout-reduce hill, a number above 0: "
                        "how fast the weight 1 / (1 + (j / s)^p) falls past "
                        "depth s. Required with hill, refused with any other "
                        "reduction. docs/train_rollout_depth.md.")
    p.add_argument("--train-rollout-distances", type=rollout_distances_arg,
                   default=None,
                   help="Comma-separated distances d, for example "
                        "1,2,4,8,16,32. Distance d is the copy that ties "
                        "f^(d-1)_t to h_{t+d}. The rollout composes every "
                        "depth up to max(d) - 1. Only the copies at the "
                        "listed distances enter the loss and the cos_err_d* "
                        "columns. The list must hold 1. --train-rollout-depth "
                        "0 (default) becomes max(d) - 1. Another depth must "
                        "be max(d) - 1. Not with --train-rollout-reduce "
                        "halving, harmonic or hill, or "
                        "--value-space-objective. "
                        "Default: off, "
                        "every depth 0..k enters. "
                        "docs/train_rollout_depth.md.")
    p.add_argument("--multi-patch-sizes", default=None,
                   help="One GRU patch encoder per patch size, e.g. "
                        "8,16,32,64,128 (#417), and one value head per size "
                        "under --value-space-objective. The body stays "
                        "shared. Each sample draws its size from its "
                        "frequency's range, as Moirai 1.0 does "
                        "(src/patch_size.py), and a batch trains one group "
                        "per size. The contrastive objective (#412) runs "
                        "L_rep and SIGReg on every row of the step, on the "
                        "time grid of the finest size, and L_align on each "
                        "row's own patches. L_pred of the split shape pairs "
                        "each patch with the next patch of its own row, and "
                        "each pair fills P/G positions of the same grid. "
                        "The EMA teacher copies the encoder of each size. "
                        "Default off: one patch size, W.")
    p.add_argument("--ema-embedding", action="store_true",
                   help="BYOL/JEPA EMA-teacher copy of the patch-embedding "
                        "(--encoder-type's input_to_latent). Non-trained; "
                        "updated each step via θ_T ← τ·θ_T + (1−τ)·θ_S. "
                        "Combined with --ema-encoder, forms the teacher "
                        "representation path whose h_{t+1} replaces the "
                        "student's as the main-contrastive POSITIVE. The "
                        "forecaster, the negatives, and the CPC term stay "
                        "on the student. Mutually exclusive with "
                        "--stopgrad-positive-h (the teacher IS the target "
                        "stop-grad). Only the xshh_allt loss shape. (#353)")
    p.add_argument("--ema-encoder", action="store_true",
                   help="BYOL/JEPA EMA-teacher copy of the transformer "
                        "encoder layers (the stack between patch-embed and "
                        "forecaster). Non-trained; updated each step via "
                        "EMA. See --ema-embedding. (#353)")
    p.add_argument("--ema-tau", type=float, default=0.99,
                   help="EMA momentum α for --ema-embedding/--ema-encoder: "
                        "the weight the teacher keeps on its own previous "
                        "value in θ_T ← α·θ_T + (1−α)·θ_S. Higher α = slower "
                        "teacher. Constant unless --ema-tau-end is given. "
                        "0 (#482) gives a teacher with no moving average: "
                        "after each step it takes the student weights, so "
                        "the targets are the student latents of the full "
                        "context, with stop-gradient. "
                        "Default 0.99 (half-life ln(0.5)/ln(α) ≈ 69 "
                        "steps). (#353)")
    p.add_argument("--ema-tau-end", type=float, default=None,
                   help="End value of a LINEAR α schedule (#388): α goes from "
                        "--ema-tau at step 0 to this value at --total-steps, "
                        "then holds. Omit (default) ⇒ α constant at --ema-tau, "
                        "so runs predating #388 are unchanged. 1.0 freezes the "
                        "teacher at the end of the budget. The live α is "
                        "written to <run>_losses.csv every step.")
    p.add_argument("--ema-tau-ramp-steps", type=int, default=None,
                   help="Anchor the --ema-tau-end ramp to a FIXED step count "
                        "instead of --total-steps (#393). α reaches "
                        "--ema-tau-end at this step and holds there. Runs that "
                        "stop at different budgets then follow one α curve, "
                        "which a budget-relative ramp cannot give them. Omit "
                        "(default) ⇒ the #388 behaviour, ramp over "
                        "--total-steps.")
    p.add_argument("--ema-tau-shape", choices=tuple(SCHEDULE_SHAPES),
                   default="linear",
                   help="Shape of the --ema-tau-end ramp. 'linear' (default) "
                        "is the straight line of #388, so earlier runs are "
                        "unchanged. 'cosine' has the same ends and span and "
                        "the shape of the --lr-final anneal: α = end − (end "
                        "− start)·½·(1 + cos(π·t/span)), span = "
                        "--ema-tau-ramp-steps, else --total-steps. α holds "
                        "at --ema-tau-end after the span. 'log' has the same "
                        "ends and span: α = start + (end − start)·log(1 + t)/"
                        "log(1 + span), t the step clamped to [0, span], so α "
                        "moves fast at the first steps and slowly near the "
                        "end. 'cosine' and 'log' need --ema-tau-end.")
    p.add_argument("--moco-negatives", action="store_true",
                   help="MoCo-style negatives (#374 arms 3+4): route the "
                        "cross-batch f↔h negatives through the EMA teacher "
                        "(hy_teacher_norm) instead of the student, so the "
                        "positive and the f-anchored cross-batch negatives "
                        "share one slowly-moving space. Requires "
                        "--ema-embedding/--ema-encoder and --loss-shape "
                        "cosine_similarity_batch_split_pred_rep or "
                        "cosine_similarity_batch_full_hh_negs_xshh_allt; "
                        "raises otherwise.")
    p.add_argument("--moco-rep-keys", action="store_true",
                   help="MoCo-style keys on L_rep (#374 arm bimoco / arm 6 "
                        "v2): route the three h-anchored families "
                        "(log_neg_xx, log_neg_hh_all, log_neg_xs_allt) "
                        "through the EMA teacher on the key side — student "
                        "anchor h_{b,t}, teacher keys h^T_{b',l}. Adds a "
                        "same-batch same-time student↔teacher positive; "
                        "L_rep becomes a normalized InfoNCE (positive-in-"
                        "denominator). Requires --ema-embedding/"
                        "--ema-encoder and --loss-shape in "
                        "{cosine_similarity_batch_split_pred_rep, "
                        "cosine_similarity_batch_rep_only}.")
    p.add_argument("--sigreg-embedding", action="store_true",
                   help="LeJEPA spherical SIGReg term on the patch-embedding "
                        "e_t (the GRU patch-embed output, [B,T,C,H] before "
                        "the encoder transformer stack). Pushes the pooled "
                        "marginal toward Unif(S^{K-1}); a principled, "
                        "isotropic anti-collapse term. Stateless (no buffers; "
                        "the M unit-direction projections are resampled every "
                        "forward), so checkpoints / strict-loading are "
                        "byte-for-byte unchanged. Total loss adds "
                        "--sigreg-embedding-weight · L_sigreg_embedding. (#355)")
    p.add_argument("--sigreg-encoding", action="store_true",
                   help="LeJEPA spherical SIGReg term on the encoding h_t "
                        "(the 3L transformer output — the codebase's "
                        "original_latent). Same statistic and stateless "
                        "contract as --sigreg-embedding. Total loss adds "
                        "--sigreg-encoding-weight · L_sigreg_encoding. (#355)")
    p.add_argument("--sigreg-legacy-window", action="store_true",
                   help="Restores the SIGReg integration bound W = 6/√K of "
                        "the runs before the window fix, to reproduce them. "
                        "That bound is in the unit of the projections: at "
                        "K = 384 the window stops where both characteristic "
                        "functions are within about 1e-4 of 1, so SIGReg sees "
                        "almost nothing of the distribution. Default off: "
                        "W = 6/σ = 6√K, where the target characteristic "
                        "function exp(−σ²ω²/2) has decayed. At K = 384 the "
                        "old statistic is about 1e-8 for every feature "
                        "distribution; the fixed one is about 0.03 on "
                        "isotropic features and up to about 40 on collapsed "
                        "ones (docs/sigreg.md), so a weight tuned with the "
                        "old bound acts much more strongly.")
    p.add_argument("--sigreg-latent-scale", type=sigreg_scale_arg, default=1.0,
                   help="SIGReg reads each latent (e, h, and f with "
                        "--sigreg-forecast) times this fixed factor. Its target "
                        "(the variance 1/K of each projection, K the size of "
                        "the latent) and its window stay. inv_sqrt_d gives "
                        "1/sqrt(K): the latents of plain muP, with coordinates "
                        "of about 1 at any width, then meet the target, as with "
                        "a target variance of 1 per coordinate and the weight "
                        "times sqrt(K). The factor is the same constant for each "
                        "sample and step: no normalisation. The default 1.0 "
                        "keeps the runs unchanged.")
    p.add_argument("--latent-sphere", action="store_true",
                   help="Puts the latents e, h and f on one sphere of radius "
                        "sqrt(K), K their size, so that each coordinate is "
                        "about 1. The encoder reads e on the sphere, the "
                        "forecaster reads each input token on the sphere (the "
                        "encoder output h and each fed-back output of a "
                        "rollout), and its output f is on the sphere, also for "
                        "the EMA teacher, the forecast heads and the eval. "
                        "SIGReg reads e and h before the projection: no "
                        "normalisation before SIGReg. The checkpoint keeps the "
                        "setting. Needs --forecaster-kind transformer.")
    p.add_argument("--sigreg-embedding-weight", type=float, default=0.1,
                   help="λ for L_sigreg_embedding (the e_t term) in the total "
                        "loss. LeJEPA default 0.1. No-op when "
                        "--sigreg-embedding is OFF. Independent from "
                        "--sigreg-encoding-weight so the two sides can be "
                        "tuned separately. (#359)")
    p.add_argument("--sigreg-encoding-weight", type=float, default=0.1,
                   help="λ for L_sigreg_encoding (the h_t term) in the total "
                        "loss. LeJEPA default 0.1. No-op when "
                        "--sigreg-encoding is OFF. Independent from "
                        "--sigreg-embedding-weight so the two sides can be "
                        "tuned separately. (#359)")
    p.add_argument("--sigreg-forecast", action="store_true",
                   help="SIGReg on the forecaster output f, the one-step "
                        "forecast latent, at its real positions: the "
                        "statistic of --sigreg-encoding (docs/sigreg.md). "
                        "It reads f before the latent sphere "
                        "(--latent-sphere), as it reads e and h. "
                        "Total loss adds --sigreg-forecast-weight · "
                        "L_sigreg_forecast. The losses CSV gets a trailing "
                        "column sigreg_f. Off by default.")
    p.add_argument("--sigreg-forecast-weight", type=float, default=0.1,
                   help="λ for L_sigreg_forecast (the f term). No-op when "
                        "--sigreg-forecast is OFF.")
    p.add_argument("--sigreg-m", type=int, default=1024,
                   help="Number of random unit-direction projections per "
                        "SIGReg forward call. LeJEPA default 1024. (#355)")
    p.add_argument("--sigreg-t-knots", type=int, default=17,
                   help="Trapezoidal-rule knot count for the Epps–Pulley "
                        "integral. LeJEPA default 17. (#355)")
    p.add_argument("--sigreg-n-chunk", type=int, default=8192,
                   help="Chunk size along the pooled sample axis N for the "
                        "SIGReg cos/sin integrand evaluation. Each chunk's "
                        "body is gradient-checkpointed (recomputed in "
                        "backward), so this is a real memory knob — smaller "
                        "chunk → smaller peak. Default 8192. Lower (e.g. "
                        "2048-4096) when the backbone graph is already "
                        "memory-tight. (#355)")
    p.add_argument("--shard-loss-on-batch", action="store_true",
                   help="DDP only: compute the contrastive loss on each "
                        "rank's LOCAL shard instead of all-gathering latents "
                        "to the global batch. Trades correctness for memory/"
                        "speed — the negative pool shrinks to B/world_size "
                        "(e.g. 2 GPUs → HALF the negatives), so this is NOT "
                        "the same objective as single-GPU. Default OFF: the "
                        "proper gathered loss (global negatives, identical to "
                        "1-GPU @ global B). No effect single-GPU. NOTE: "
                        "loss_tau_ref is also computed shard-local under this "
                        "flag, so that baseline column is NOT comparable to "
                        "gathered/single-GPU runs — don't plot them together.")
    p.add_argument("--synth-kind", default="periodic",
                   choices=["periodic", "composite", "forked-arma"],
                   help="On-the-fly synthesizer. 'periodic' (default) is the "
                        "clean single-primitive generator from synthetic_periodic. "
                        "'composite' is the TimesFM-style stacked recipe "
                        "(trend + ARIMA + 2 free waves + 1 seas-tied wave) "
                        "from synthetic_composite.")
    p.add_argument("--enable-pulse", action="store_true",
                   help="Composite-only: enable the PULSE primitive (sparse "
                        "burst train) as a 4th option alongside sin/sq/saw. "
                        "Targets the spike-deficit identified in phase-1 "
                        "(bizitobs_application, bitbrains).")
    p.add_argument("--seas-heavy", action="store_true",
                   help="Composite-only: swap (2 free waves + 1 seas-tied) → "
                        "(1 free wave + 2 seas-tied). Boosts periodic-signal "
                        "coverage in seas-tied-on rows; targets the "
                        "wave-dilution losses identified in phase-1 (solar/H, "
                        "bizitobs_l2c/H — strongly periodic configs where "
                        "composite hurt EWMA-128).")
    p.add_argument("--more-primitives", action="store_true",
                   help="Composite-only: add TRIANGLE and HALF_SIN waveforms "
                        "to the {sin, square, saw} pool. Targets the "
                        "diversity-vs-quantity insight from phase-2: more "
                        "distinct primitives, not more copies of the same.")
    p.add_argument("--env-gain-max", type=float, default=10.0,
                   help="Composite-only: upper bound of the multiplicative "
                        "exp(λt) envelope total gain (default 10× growth or "
                        "decay across T). Set to 100 to expose covid-style "
                        "100× explosive trends; range becomes (1/max, max) so "
                        "log-symmetric around 1.")
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def inert_inputs(inputs, active):
    """``(x_norm, labels)`` of one pass of a row objective (#421, #412).

    ``active`` (bool, one per row) makes every other row read zeros, and a
    mixup batch builds its label embeddings again on this pass's graph.
    None: every row as it is. ``labels`` holds the label keyword arguments
    of ``prepare_encoder_input``.
    """
    x_norm = inputs["x_norm"]
    freq_embs, seas_embs = inputs["freq_embs"], inputs["seasonality_embs"]
    if active is not None:
        x_norm = x_norm.masked_fill(~active.view(-1, 1, 1), 0.0)
        if inputs.get("label_embs") is not None:
            # The mixup embeddings again, on a new graph for this pass.
            freq_embs, seas_embs = inputs["label_embs"]()
    return x_norm, dict(freq_ids=inputs["freq_ids"], freq_embs=freq_embs,
                        seasonality_ids=inputs["seasonality_ids"],
                        seasonality_embs=seas_embs)


def value_objective(model, inputs, args, multi_patch_sizes, active=None):
    """The value-space objective of one step (#415, #417, #419, #421).

    ``inputs`` holds the batch after every transform: ``x_norm``,
    ``sample_sizes``, ``target_mask``, ``pad_mask`` and the label inputs.
    ``active`` (bool, one per row) makes every other row inert for
    --skip-nan-samples: zero inputs, no target, and no share of the loss.
    None: every row.
    """
    x_norm, labels = inert_inputs(inputs, active)
    target = inputs["target_mask"]
    start = (None if getattr(args, "keep_start_window_targets", False)
             else inputs.get("start_mask"))
    if start is not None:
        # No term predicts a value of the EWMA's first window: every input
        # before it reads that window's mean and variance.
        target = ~start if target is None else target & ~start
    if active is not None:
        rows = active.view(-1, 1, 1)
        target = rows.expand_as(x_norm) if target is None else target & rows
    kw = dict(depth=args.train_rollout_depth, reduce=args.train_rollout_reduce,
              pad_mask=inputs["pad_mask"], target_mask=target, **labels)
    if multi_patch_sizes:
        return multi_patch_value_objective(
            model, x_norm, inputs["sample_sizes"], active=active,
            rms_weight=args.patch_rms_weight, **kw)
    return value_space_objective(model, x_norm, **kw)


# ---------------------------------------------------------------------------
# The contrastive objective by row (#412)
#
# The mean/std scaling, the patch sizes and the row drop of #421 reach the
# contrastive objective here. A contrastive term couples the rows of a batch:
# its in-batch negatives, its MoCo keys and its SIGReg statistics read every
# row. So a row leaves the objective through the masks of #419: an inert row
# reads zeros, and every one of its patches counts as padding, which no term
# reads as an anchor, a key, a positive or a sample of a statistic.
# ---------------------------------------------------------------------------

def size_groups(sample_sizes, base_size):
    """``{P: rows}``: the rows of each patch size (#417). A step that draws
    no size is one group, ``{W: None}``, every row at the base size."""
    if sample_sizes is None:
        return {base_size: None}
    return patch_size_groups(sample_sizes)


def take_rows(tensor, rows):
    """``tensor[rows]``: the tensor itself when ``rows`` is None, and None
    for an input the step does not carry."""
    if tensor is None or rows is None:
        return tensor
    return tensor[rows.to(tensor.device)]


def group_forward(model, x_norm, labels, size, args, pad=None):
    """The latents of one forward at patch size ``size`` (#412), in the
    layout and the precision of ``forward_step``: ``f`` and ``o``, the
    teacher's ``o`` and the patch embedding ``e`` when the run reads them,
    and the rollout depths (#373), which advance ``size`` values each.
    ``f_raw`` and ``rollout_raw`` are f and its depths before the latent
    sphere, or None when the run reads none (``wants_raw_forecast``)."""
    B, T_raw, C = x_norm.shape
    xr = model.prepare_encoder_input(x_norm, patch_size=size, **labels)
    want_embed = args.sigreg_embedding or args.sigreg_encoding
    want_raw = wants_raw_forecast(args)
    out = model.transformer(xr, return_embed=want_embed,
                            return_raw_forecast=want_raw)

    def latent(t):
        return (t.reshape(B, C, T_raw // size, model.H).permute(0, 2, 1, 3)
                .float())
    f, o = latent(out[0]), latent(out[1])
    teacher = (model.teacher_forward(xr).float()
               if args.ema_embedding or args.ema_encoder else None)
    rollout, rollout_raw = raw_rollout_depths(model, f, o, args, pad)
    return SimpleNamespace(
        f=f, o=o, teacher=teacher, e=out[2].float() if want_embed else None,
        rollout=rollout, f_raw=latent(out[-1]) if want_raw else None,
        rollout_raw=rollout_raw)


def wants_raw_forecast(args):
    """Whether a term of the run reads f before the latent sphere: SIGReg
    on f (--sigreg-forecast) or the l2_raw L_align."""
    return args.sigreg_forecast or args.align_loss_kind == "l2_raw"


def raw_rollout_depths(model, f, o, args, pad=None):
    """``(depths, raw_depths)`` of the forward output ``f``
    (``forecaster_depths``). ``raw_depths``, the depths before the latent
    sphere, only under the l2_raw L_align, else None."""
    if args.align_loss_kind != "l2_raw":
        return forecaster_depths(model, f, o, args, pad), None
    return forecaster_depths(model, f, o, args, pad, raw=True)


def group_padding(pad_mask, rows, size, active, shape, start_mask=None,
                  no_target=None):
    """``[n, T, C]`` bool: the patches of one group that no term may read
    (#419, #412), its zero padding, the patches whose next patch starts in
    the EWMA's first window or in the context (start_window_anchors), every
    patch of a window with no target (``no_target``, ``[B, 1, C]``, #482)
    and every patch of an inert row. None when the group has none.
    ``shape`` is the step's ``[B, T_raw, C]``."""
    pad = (None if pad_mask is None
           else patch_padding(take_rows(pad_mask, rows), size))
    if start_mask is not None:
        start = start_window_anchors(take_rows(start_mask, rows), size)
        pad = start if pad is None else pad | start
    if no_target is not None:
        whole = take_rows(no_target, rows).expand(-1, shape[1] // size, -1)
        pad = whole if pad is None else pad | whole
    if active is None:
        return pad
    inert = ~take_rows(active, rows).view(-1, 1, 1)
    if pad is None:
        n = shape[0] if rows is None else len(rows)
        pad = torch.zeros(n, shape[1] // size, shape[2], dtype=torch.bool,
                          device=active.device)
    return pad | inert


def add_terms(total, part, share):
    """Add one group's unweighted terms to ``total``, weighted by its share
    of the rows (#412). A term starts at 0.0."""
    for name, term in part.items():
        total[name] = total.get(name, 0.0) + share * term


def add_values(total, part, share):
    """Add one group's term values to the step's, weighted by its share
    (#412). A value stays NaN until a group computes it."""
    for key, value in part.items():
        if key == "terms":
            add_terms(total[key], value, share)
        elif not math.isnan(value):
            base = 0.0 if math.isnan(total[key]) else total[key]
            total[key] = base + share * value


def grouped_contrastive_terms(model, lats, pads, counts, args, rep_w, tau):
    """The contrastive terms of a step whose rows all read one patch size
    (#412): the whole objective on that group. Returns ``(loss, values)``.
    With no active row the loss is a zero on the graph: the step trains on
    nothing. Several sizes: ``multi_size_contrastive_terms``, so the batch
    terms read every row."""
    n = sum(counts.values())
    loss, values = None, no_contrastive_values()
    for size, lat in lats.items():
        if not counts[size]:
            continue
        part, part_values = contrastive_terms(model, lat, args, rep_w, tau,
                                              pads[size])
        share = counts[size] / n
        loss = share * part if loss is None else loss + share * part
        add_values(values, part_values, share)
    if loss is None:
        loss = sum(0.0 * lat.o.sum() for lat in lats.values())
    return loss, values


def common_grid(lats, pads):
    """The latents of every group on one time grid, the finest size G's
    (#412): a latent of size P fills P / G positions, so the rows line up
    in time and have one length. ``token`` (``[B, T]``) names the patch
    each position repeats, so L_rep keeps a patch's copies out of its own
    negatives. The positions that are padding on every row are cut."""
    G = min(lats)
    parts = []
    for size in sorted(lats):
        lat, r = lats[size], size // G
        n, T, C = lat.o.shape[:3]
        pad = pads[size]
        if pad is None:
            pad = torch.zeros(n, T, C, dtype=torch.bool, device=lat.o.device)
        token = torch.arange(T, device=lat.o.device).repeat_interleave(r)
        parts.append([None if t is None else t.repeat_interleave(r, dim=1)
                      for t in (lat.f, lat.o, lat.teacher, lat.e, pad,
                                getattr(lat, "f_raw", None))]
                     + [token.expand(n, -1)])
    f, o, teacher, e, pad, f_raw, token = (
        None if parts[0][i] is None else torch.cat([p[i] for p in parts])
        for i in range(7))
    real = (~pad).any(dim=2).any(dim=0)
    start = int(real.nonzero()[0]) if real.any() else 0
    def cut(t):
        return None if t is None else t[:, start:]
    return SimpleNamespace(f=cut(f), o=cut(o), teacher=cut(teacher),
                           e=cut(e), pad=cut(pad), token=cut(token),
                           f_raw=cut(f_raw))


def multi_size_contrastive_terms(model, lats, pads, counts, args, rep_w,
                                 tau):
    """The contrastive terms of a step whose rows read several patch sizes
    (#412). The batch terms read every row of the step: L_rep, with its
    MoCo keys, and SIGReg run once on the common grid (``common_grid``),
    where the rows line up in time and weigh the same. L_pred of the split
    shape reads every row too (``grid_main_terms``). L_align pulls each
    patch toward the next patch of its own row, rollout depths included,
    so it runs on each group's own grid, weighted by the group's share of
    the active rows. Returns ``(loss, values)`` as ``contrastive_terms``
    does."""
    if args.align_moco_loss_weight > 0 or args.cpc_infonce_weight > 0:
        raise SystemExit("--align-moco-loss-weight and --cpc-infonce-weight "
                         "do not run on the common grid of the patch sizes "
                         "(#412).")
    n = sum(counts.values())
    values = no_contrastive_values()
    if not n:
        return sum(0.0 * lat.o.sum() for lat in lats.values()), values
    live = [size for size in lats if counts[size]]  # a group with no active
    grid = common_grid({s: lats[s] for s in live},  # row leaves every term
                       {s: pads[s] for s in live})
    loss = grid.o.new_zeros(()) + grid_main_terms(
        lats, pads, live, grid, args, rep_w, tau, values["terms"])
    loss = loss + group_align_terms(lats, pads, counts, args, values)
    for on, weight, key, latent in (
            (args.sigreg_embedding, args.sigreg_embedding_weight, "sigreg_e",
             grid.e),
            (args.sigreg_encoding, args.sigreg_encoding_weight, "sigreg_h",
             grid.o),
            (args.sigreg_forecast, args.sigreg_forecast_weight, "sigreg_f",
             raw_forecast(grid))):
        if on:
            term = sigreg_term(latent, args, grid.pad)
            loss = loss + weight * term
            values[key] = term.item()
    return loss, values


def grid_main_terms(lats, pads, live, grid, args, rep_w, tau, terms):
    """The main loss of a step whose rows read several patch sizes (#412):
    L_rep on the common grid, and L_pred of the split shape on the grid of
    its pairs (``pred_groups``). 0.0 under --no-main-contrastive-loss.
    ``terms`` receives their unweighted values."""
    if args.no_main_contrastive_loss:
        return 0.0
    loss = rep_only_term(
        grid.o, LOSS_SPEC, grid.pad, tau_override=tau,
        teacher_original_latent=grid.teacher, rep_loss_weight=rep_w,
        same_token=grid.token, term_out=terms)
    if args.loss_shape != SPLIT_SHAPE:
        return loss
    return loss + grid_pred_term(
        pred_groups(lats, pads, live), LOSS_SPEC, tau_override=tau,
        depth_reduce=args.train_rollout_reduce, term_out=terms)


def pred_groups(lats, pads, live):
    """The groups of L_pred on a step with several patch sizes (#412).

    Each group makes its pairs on its own grid, rollout depths included,
    and ``grid_pred_term`` puts them on the grid of the finest live size G.
    ``ratio`` is P / G for the group of size P. ``live``: the sizes with an
    active row.
    """
    finest = min(live)
    return [SimpleNamespace(f=lats[s].f, o=lats[s].o,
                            teacher=lats[s].teacher, rollout=lats[s].rollout,
                            pad=pads[s], ratio=s // finest)
            for s in sorted(live)]


def group_align_terms(lats, pads, counts, args, values):
    """L_align of each group on its own grid (#412), with its rollout
    depths, weighted by the group's share of the active rows. Writes the
    unweighted values to ``values["terms"]``: ``l_align``, the depth-0
    copy, and ``l_align_d<j>``, the copy of each depth j. Each one adds up
    by the share of the group."""
    if args.align_loss_weight <= 0:
        return 0.0
    n = sum(counts.values())
    total, logged = 0.0, {}
    for size, lat in lats.items():
        if not counts[size]:
            continue
        if args.align_target == "teacher" and lat.teacher is None:
            raise SystemExit("--align-target teacher but no teacher latents "
                             "at the loss call (#382).")
        target = lat.teacher if args.align_target == "teacher" else None
        share, part = counts[size] / n, {}
        f, depths = align_inputs(lat, args)
        total = total + share * align_loss(
            f, lat.o, args.align_loss_weight, target_latent=target,
            rollout_latents=depths,
            depth_reduce=args.train_rollout_reduce,
            depth_hill=rollout_hill(args), pad_patches=pads[size],
            term_out=part, kind=args.align_loss_kind)
        add_terms(logged, part, share)
    values["terms"].update(logged)
    return total


def restrict(lat, pad, keep):
    """The latents of one group and its padding, on the rows ``keep``
    marks. None or all True: the group as it is."""
    if keep is None or bool(keep.all()):
        return SimpleNamespace(**vars(lat), pad=pad)

    def cut(t):
        return None if t is None else t[keep]
    return SimpleNamespace(f=cut(lat.f), o=cut(lat.o),
                           teacher=cut(lat.teacher), e=cut(lat.e),
                           rollout=[cut(r) for r in lat.rollout], pad=cut(pad))


def forward_faults(lats, groups, n_rows, device):
    """bool, one per row: True where the row's forward is not finite
    (#412). A forward reads its own row only, so a fault there is the
    row's own. The row search reads it (``search_order``)."""
    faults = torch.zeros(n_rows, dtype=torch.bool, device=device)
    for size, lat in lats.items():
        # A rollout depth is None when --train-rollout-distances leaves it
        # out of the loss.
        parts = [t for t in (lat.f, lat.o, *lat.rollout, lat.e, lat.teacher)
                 if t is not None]
        bad = torch.stack([~torch.isfinite(t.detach()).flatten(1).all(1)
                           for t in parts]).any(0)
        rows = groups[size]
        if rows is None:
            faults |= bad
        else:
            faults[rows.to(device)] |= bad
    return faults


def diagnostic_group(lats, pads, groups, counts, active, base_size):
    """The latents the trainer's diagnostics read (#412). They read one
    sequence length, so one group: the base size's when it has an active
    row, else the group with the most (``_diagnostic_latents``). Its active
    rows only, or every row when no row of the step is active."""
    if not any(counts.values()):
        counts, active = {s: len(lat.o) for s, lat in lats.items()}, None
    size = (base_size if counts.get(base_size)
            else max(counts, key=counts.get))
    keep = None if active is None else take_rows(active, groups[size])
    return restrict(lats[size], pads[size], keep)


def contrastive_objective(model, inputs, args, multi_patch_sizes, active=None,
                          *, rep_w=None):
    """The contrastive objective of one step, by row (#412).

    The rows split by patch size (#417). A single-size run is one group.
    Every group first runs its forward at its size P: its own patch encoder
    (and the teacher's copy), and a rollout that advances P values per
    depth. So a pass draws the same dropout and DropKey masks for each row,
    whatever rows are active. With one group, the whole contrastive
    objective of the run runs on it (``grouped_contrastive_terms``). With
    several, the batch terms read every row of the step on one time grid
    and L_align reads each row's own patches
    (``multi_size_contrastive_terms``).

    ``active`` (bool, one per row, --skip-nan-samples) makes every other
    row inert: zero inputs, and every patch of it masked as padding, so it
    leaves every term, as an anchor, a key, a positive and a sample of a
    batch statistic. ``inputs["active"]``, when present, marks the rows no
    pass may train on (a step whose every window is far, #421). None: every
    row. ``rep_w`` is the L_rep weight of the step (#409).

    Returns ``(loss, f_lat, o_lat, extra)``. ``f_lat``, ``o_lat`` and
    ``extra`` (teacher, e, rollout, pad and the term ``values``) are those
    of the diagnostic group (``diagnostic_group``). ``extra.faults`` marks
    the rows whose forward is not finite (``forward_faults``).
    """
    base = inputs.get("active")
    if base is not None:
        active = base if active is None else active & base
    x_norm, labels = inert_inputs(inputs, active)
    groups = size_groups(inputs["sample_sizes"], model.W)
    lats = {size: group_forward(
                model, take_rows(x_norm, rows),
                {k: take_rows(v, rows) for k, v in labels.items()}, size, args,
                pad=group_padding(inputs["pad_mask"], rows, size, None,
                                  x_norm.shape))
            for size, rows in groups.items()}
    pads = {size: group_padding(inputs["pad_mask"], rows, size, active,
                                x_norm.shape, inputs.get("start_mask"),
                                inputs.get("no_target"))
            for size, rows in groups.items()}
    counts = {size: (len(lats[size].o) if active is None
                     else int(take_rows(active, rows).sum()))
              for size, rows in groups.items()}
    tau = model.tau().float() if args.learnable_tau else None
    terms = (grouped_contrastive_terms if len(lats) == 1
             else multi_size_contrastive_terms)
    with torch.amp.autocast('cuda', enabled=False):
        loss, values = terms(model, lats, pads, counts, args, rep_w, tau)
    diag = diagnostic_group(lats, pads, groups, counts, active, model.W)
    faults = forward_faults(lats, groups, x_norm.shape[0], x_norm.device)
    return loss, diag.f, diag.o, SimpleNamespace(
        teacher=diag.teacher, e=diag.e, rollout=diag.rollout, pad=diag.pad,
        values=values, faults=faults)


def step_objective(args, rep_w):
    """The objective a row step calls, and each pass of a row search calls
    again: None for the value-space objective (``value_objective``, looked
    up at call time), else the contrastive objective by row with this
    step's L_rep weight."""
    if args.value_space_objective:
        return None
    return functools.partial(contrastive_objective, rep_w=rep_w)


def mixed_label_embeddings(model, mix, freq_ids, seasonality_ids, kept):
    """A function that builds the mixup label embeddings of the kept rows
    (#421 --skip-nan-samples).

    maybe_mixup builds them from the model's tables, so they carry the
    graph of the first pass, which its backward frees. Each later pass
    builds them again, with the same weight and partners: the same values
    on a new graph. ``kept`` maps the rows of the step to the rows of the
    batch before the z-filter.
    """
    a, partner = mix["weight"], mix["partner"][kept]

    def embs():
        out = []
        for table, ids in ((model.freq_embedding, freq_ids),
                           (model.seasonality_embedding, seasonality_ids)):
            out.append(None if table is None else
                       a * table(ids[kept]) + (1 - a) * table(ids[partner]))
        return tuple(out)
    return embs


def drop_bad_rows(model, inputs, args, multi_patch_sizes, rng, device,
                  pass_is_bad, input_grad=None, objective=None, faults=None):
    """The step without the rows that make it bad (#421).

    ``pass_is_bad(loss_value, active_count)`` judges one pass while the model
    holds its gradients. The search (src/nan_skip.py) runs passes with some
    rows active and the others inert. Every pass restores ``rng``, the random
    state from before the first pass, and keeps every row in the batch.
    Returns ``(culprits, passes, result)``: ``result`` is the ``(loss, f_lat,
    o_lat, extra)`` of the last pass, with the culprits inert, whose
    gradients the model then holds. None when every row is bad: skip the
    step, and the model holds no gradient. ``input_grad``, the gradient of
    the first pass with respect to each row's values, gives the outlier
    rows and the ranking the search tries first. ``objective`` is the row
    objective of the step (``step_objective``). None is ``value_objective``.
    ``faults`` marks the rows whose first forward is not finite (the
    contrastive objective by row, #412, ``search_order``).
    """
    B = inputs["x_norm"].shape[0]
    inputs = dict(inputs, x_norm=inputs["x_norm"].detach())
    last = {}

    def run(active):
        model.zero_grad(set_to_none=True)
        restore_rng(rng, device)
        out = (objective or value_objective)(model, inputs, args,
                                             multi_patch_sizes, active)
        out[0].backward()
        return out

    def is_bad(rows):
        active = torch.zeros(B, dtype=torch.bool, device=device)
        active[list(rows)] = True
        last["out"] = run(active)
        return pass_is_bad(last["out"][0].item(), len(rows))

    culprits, passes, clean = find_culprits(
        is_bad, range(B), *search_order(input_grad, faults))
    if not clean:
        model.zero_grad(set_to_none=True)
        return culprits, passes, None
    return culprits, passes, last["out"]


def skip_nan_rows(model, inputs, args, multi_patch_sizes, rng, device,
                  input_grad=None, objective=None, faults=None):
    """--skip-nan-samples: drop the rows of a non-finite step."""
    return drop_bad_rows(model, inputs, args, multi_patch_sizes, rng, device,
                         lambda loss, n: not is_finite_step(loss, model),
                         input_grad, objective, faults)


def skip_spike_rows(model, inputs, args, multi_patch_sizes, rng, device,
                    guard, input_grad=None, objective=None, faults=None):
    """--skip-spike-samples: drop the rows of a step whose gradient norm is a
    spike, and every non-finite row with them."""
    B = inputs["x_norm"].shape[0]

    def bad(loss, n):
        return (not is_finite_step(loss, model)
                or total_grad_norm(model) > guard.threshold(n, B))
    return drop_bad_rows(model, inputs, args, multi_patch_sizes, rng, device,
                         bad, input_grad, objective, faults)


def nan_rows_report(step, culprits, meta, args, kind="nan"):
    """The log lines of the rows --skip-nan-samples (kind "nan") or
    --skip-spike-samples (kind "spike") dropped at ``step``, and the file of
    their data (#421). ``meta`` holds the step's batch: the rows as loaded
    and as the model reads them, and per row its kind, labels, patch size,
    split and max |z|."""
    names = FREQ_VOCABS[args.freq_vocab]
    rows = [int(meta["kept"][r]) for r in culprits]
    mix = meta["mixup"] or {}
    lines = []
    for r, row in zip(culprits, rows):
        source = meta["row_kind"][row]
        if "partner" in mix:
            partner = int(mix["partner"][row])
            source += (f", mixed {mix['weight']:.3g} with row {partner} "
                       f"({meta['row_kind'][partner]})")
        size = meta["patch_size"]
        split = meta["split"]
        freq = ("-" if meta["freq_ids"] is None
                else names[int(meta["freq_ids"][row])])
        lines.append(
            f"  row {row}: {source}, freq {freq}"
            f", patch {int(size[r]) if size is not None else '-'}"
            f", split {int(split[row]) if split is not None else '-'}"
            f", max |z| "
            f"{float(meta['max_z'][row]) if meta['max_z'] is not None else float('nan'):.4g}")
    path = os.path.join(args.save_dir, f"{args.run_name}_{kind}_rows_{step}.pt")
    torch.save({"step": step, "rows": rows, "lines": lines,
                "loaded": meta["loaded"][rows].cpu(),
                "values": meta["values"][rows].cpu(),
                "x_norm": meta["x_norm"][list(culprits)].cpu(),
                "mixup": {k: (v.cpu() if torch.is_tensor(v) else v)
                          for k, v in mix.items()}}, path)
    return lines, path


def announce_dropped(kind, step, found, seconds, meta, args, extra=""):
    """Print the rows a --skip-nan-samples or --skip-spike-samples search
    dropped at ``step`` and save their data. ``found`` is the ``(culprits,
    passes, result)`` of the search. Returns the count for the losses CSV:
    the rows dropped, or -1 for a skipped step."""
    culprits, passes, result = found
    total = meta["x_norm"].shape[0]
    tag = f"[skip-{kind}] step {step}:"
    if result is None:
        print(f"{tag} every row is bad ({passes} passes, {seconds:.1f} s). "
              f"The step is skipped.", flush=True)
        return -1
    lines, path = nan_rows_report(step, culprits, meta, args, kind)
    print(f"{tag} {len(culprits)} of {total} rows dropped after {passes} "
          f"passes ({seconds:.1f} s){extra}, loss {result[0].item():.4f} "
          f"without them. Rows: {path}")
    print("\n".join(lines), flush=True)
    return len(culprits)


def zero_time_scale_embedding_(model):
    """Set the frequency and seasonality tables of ``model`` to 0 and freeze
    them (#482): the model then reads no time scale. Returns the count of
    tables. A frozen table gets no gradient, so AdamW and its weight decay
    leave it at 0."""
    tables = [m.embedding.weight for m in (model.freq_embedding,
                                           model.seasonality_embedding)
              if m is not None]
    with torch.no_grad():
        for table in tables:
            table.zero_()
            table.requires_grad_(False)
    return len(tables)


def random_sign_flip(x):
    B, T, C = x.shape
    signs = torch.where(torch.rand(B, 1, C, device=x.device) < 0.5,
                        torch.ones(1, device=x.device),
                        -torch.ones(1, device=x.device))
    return x * signs


def forward_step(model, x, freq_ids=None, freq_embs=None,
                  seasonality_ids=None, seasonality_embs=None,
                  want_teacher=False, want_embed=False, want_raw=False):
    """Apply RevEWMNorm + transformer with optional freq + seasonality
    embeddings + optional patch-stats. Routes through
    ``model.prepare_encoder_input`` so the patching path is identical to
    ``model.forward`` and to the head-trainer's ``extract_*_latents``.

    When ``want_teacher=True`` (only meaningful with --ema-embedding/
    --ema-encoder), also runs the model's teacher representation path on
    the same prepared input and returns ``teacher_o_lat`` in the same
    ``[B, T, C, H]`` layout as ``o_lat`` — the EMA-target encoder output
    the loss substitutes for the student's positive (#353).

    When ``want_embed=True`` (used by the SIGReg term, #355), also returns
    the patch-embedding output ``e_lat`` in ``[B, T, C, H]`` layout — the
    GRU patch-embed output, before the encoder transformer stack. Returned
    as the last tensor of the tuple so the existing ``f_lat, o_lat``
    (optionally ``, teacher_o_lat``) prefix is preserved.

    ``want_raw=True`` appends ``f_raw``, the forecaster output before the
    latent sphere in the layout of ``f_lat``, after every other tensor.
    """
    H = model.H
    if model.rev_norm is not None:
        x = model.rev_norm(x, mode='norm')
    B, T_raw, C = x.shape
    T = T_raw // model.W
    xr = model.prepare_encoder_input(
        x, freq_ids=freq_ids, freq_embs=freq_embs,
        seasonality_ids=seasonality_ids, seasonality_embs=seasonality_embs)
    cpc = getattr(model, 'forecaster_kind', 'transformer') in ('cpc', 'linear_cpc')
    out = model.transformer(xr, return_multi=cpc, return_embed=want_embed,
                            return_raw_forecast=want_raw)
    if want_embed:
        f_flat, o_flat, e_in = out[:3]
    else:
        f_flat, o_flat = out[:2]
        e_in = None

    def forecast_latent(flat):
        if cpc:
            # flat is the [B*C, T, K, H] multi-step stack. Keep K as a 4th
            # axis so the loss sees [B, T, C, K, H]. Diagnostics in main()
            # slice k=1.
            K = flat.shape[2]
            return flat.reshape(B, C, T, K, H).permute(0, 2, 1, 3, 4)
        return flat.reshape(B, C, T, H).permute(0, 2, 1, 3)
    f_lat = forecast_latent(f_flat)
    o_lat = o_flat.reshape(B, C, T, H).permute(0, 2, 1, 3)
    # e_in is captured PRE-permute, so it is already [B, T, C, H].
    e_lat = e_in
    teacher_o_lat = model.teacher_forward(xr) if want_teacher else None
    raw = (forecast_latent(out[-1]),) if want_raw else ()
    if want_teacher and want_embed:
        return (f_lat, o_lat, teacher_o_lat, e_lat) + raw
    if want_teacher:
        return (f_lat, o_lat, teacher_o_lat) + raw
    if want_embed:
        return (f_lat, o_lat, e_lat) + raw
    return (f_lat, o_lat) + raw


def maybe_mixup(x, freq_ids, seasonality_ids, model, args, info=None):
    """With prob p, linearly interpolate X and label embeddings between
    randomly-paired batch items.

    Returns ``(x, freq_ids, freq_embs, seasonality_ids, seasonality_embs)``.
    ``*_embs`` are None when no mixup applies (caller passes ids directly to
    the model so it does its own lookup). When mixup applies, ``*_embs``
    are pre-mixed tensors and ids are unused by the model lookup.

    With zero left padding (#419), a mixed row keeps the longer padding of
    its two rows at exactly 0, and its values exist only where both rows
    hold real values (#421). Without it, rows mix as before.

    ``info`` (a dict, CF_NAN_DEBUG) receives the weight and the partner
    rows of a mixup that applies.
    """
    no_freq = model.freq_embedding is None
    no_seas = model.seasonality_embedding is None
    if args.mixup_p <= 0 or (no_freq and no_seas):
        return x, freq_ids, None, seasonality_ids, None
    if torch.rand(()).item() >= args.mixup_p:
        return x, freq_ids, None, seasonality_ids, None

    a = float(torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha).sample())
    B = x.shape[0]
    idx = torch.randperm(B, device=x.device)
    x_mix = a * x + (1 - a) * x[idx]
    if getattr(model.rev_norm, "skip_leading_zeros", False):
        x_mix = zero_union_padding(x_mix, x, x[idx])
    if info is not None:
        info.update(weight=a, partner=idx)

    if not no_freq:
        emb_a = model.freq_embedding(freq_ids)
        emb_b = model.freq_embedding(freq_ids[idx])
        freq_emb_mix = a * emb_a + (1 - a) * emb_b
    else:
        freq_emb_mix = None

    if not no_seas:
        emb_a = model.seasonality_embedding(seasonality_ids)
        emb_b = model.seasonality_embedding(seasonality_ids[idx])
        seas_emb_mix = a * emb_a + (1 - a) * emb_b
    else:
        seas_emb_mix = None

    return x_mix, freq_ids, freq_emb_mix, seasonality_ids, seas_emb_mix


def parse_extra_save_steps(spec):
    """Parse a comma-separated list of extra checkpoint steps.

    None / empty → empty set. Used by --extra-save-steps to add off-cadence
    snapshots on top of --save-every without changing the base cadence.

    Raises SystemExit if any entry is not a positive integer, or if two
    entries fall in the same 1000-block. The snapshot filename is
    `{run}_{step // 1000}k.pth`, so two extras within the same 1000-block
    (for example 2500 and 2800) would silently overwrite each other. Reject at
    parse time rather than during training when the collision surfaces
    hours in.
    """
    if not spec:
        return frozenset()
    try:
        vals = [int(s.strip()) for s in spec.split(",") if s.strip()]
    except ValueError as e:
        raise SystemExit(
            f"--extra-save-steps: cannot parse {spec!r} as a comma-"
            f"separated list of integers ({e}).")
    if any(v <= 0 for v in vals):
        raise SystemExit(
            f"--extra-save-steps: every entry must be > 0; got {vals!r}.")
    blocks = {}
    for v in vals:
        b = v // 1000
        if b in blocks and blocks[b] != v:
            raise SystemExit(
                f"--extra-save-steps: entries {blocks[b]} and {v} share "
                f"1000-block {b} — snapshot filename `_{b}k.pth` would "
                f"overwrite. Space them into distinct 1000-blocks.")
        blocks[b] = v
    return frozenset(vals)


def parse_multi_patch_sizes(args):
    """--multi-patch-sizes as a sorted tuple of ints, or () when off (#417).

    Raises SystemExit when the run cannot train the sizes: more than one
    rank, a contrastive objective with a term that takes no row mask or with
    the CPC auxiliary (#412), a set that leaves a frequency without a size,
    or a window that holds too few patches of the largest size for the
    rollout.
    """
    if args.multi_patch_sizes is None:
        return ()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("--multi-patch-sizes runs its patch-size groups on one "
                         "rank: two ranks draw different sizes, so their "
                         "gathers and gradient averages do not match. Run it "
                         "on one GPU.")
    refusal = row_mask_refusal("--multi-patch-sizes", args)
    if refusal:
        raise SystemExit(refusal)
    if not args.value_space_objective and args.cpc_infonce_weight > 0:
        raise SystemExit("--multi-patch-sizes: the CPC auxiliary "
                         "(--cpc-infonce-weight) does not run on the common "
                         "grid of the patch sizes (#412).")
    try:
        sizes = tuple(sorted({int(s) for s in args.multi_patch_sizes.split(",")}))
        check_patch_sizes(sizes, base_size=MODEL_CONFIG["W"])
    except ValueError as e:
        raise SystemExit(f"--multi-patch-sizes {args.multi_patch_sizes}: {e}")
    check_window_holds_patches(args, sizes)
    return sizes


def check_window_holds_patches(args, sizes):
    """A rollout of depth k supervises patch t + 1 + k, so a window needs
    k + 2 whole patches at every size (#417)."""
    need = args.train_rollout_depth + 2
    if any(args.t_raw % p or args.t_raw // p < need for p in sizes):
        raise SystemExit(f"--multi-patch-sizes: --t-raw {args.t_raw} must hold "
                         f"a whole number of patches, and at least {need}, "
                         f"at every size of {sizes}.")


def should_snapshot(step, save_every, extra_steps):
    """True at step > 0 if step matches --save-every or is in the extras set."""
    if step <= 0:
        return False
    return (step % save_every == 0) or (step in extra_steps)


def mup_setup(model, model_config, args):
    """The muP init of ``model`` and its AdamW parameter groups (src/mup.py),
    against the same flags at --mup-base-d-model (the base model) and at twice
    that width (the delta model, which shows the dimensions that scale). Both
    live on the meta device and draw no random number, so a run at the base
    width with the init factors at 1 is the run without muP. Prints the
    classes of the tensors."""
    base_heads = args.mup_base_n_heads or args.n_heads
    base_config = dict(model_config, H=args.mup_base_d_model, nhead=base_heads)
    delta_heads = base_heads if base_heads == args.n_heads else 2 * base_heads
    delta_config = dict(model_config, H=2 * args.mup_base_d_model, nhead=delta_heads)
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        base = ConfigurableModel(**base_config)
        delta = ConfigurableModel(**delta_config)
    rules = parameter_rules(model, base, delta)
    stacks = mup_depth_stacks(model, args)
    groups = init_groups(rules, {k: len(layers) for k, (layers, _, _) in stacks.items()})
    mup_init_(model, rules, args.mup_init_input, args.mup_init_hidden,
              args.mup_init_output, groups)
    n_attn = mup_attention_(model, base, args.mup_attn_mult)
    n_depth = mup_depth_([(layers, n, b) for layers, n, b in stacks.values()],
                         args.mup_depth_alpha)
    depth_lr = (depth_lr_mults(model, {k: (n, b) for k, (_, n, b) in stacks.items()},
                               args.mup_depth_alpha)
                if args.mup_depth_alpha != 1.0 else {})
    depths = ", ".join(f"{k.rstrip('.')} {n} on base {b}" for k, (_, n, b) in stacks.items())
    print(f"muP: base d_model {base_config['H']} with {base_heads} heads; "
          f"{mup_summary(rules)}; init x {init_summary(model, groups, args)}; attention x "
          f"{args.mup_attn_mult:g}: {n_attn} attention layers with the muP logit scale; depth alpha "
          f"{args.mup_depth_alpha:g}: {depths}, {n_depth} layers with a branch scale")
    return mup_param_groups(model, rules, args.lr, args.weight_decay, depth_lr)


def init_summary(model, groups, args):
    """The three init factors with the count of weights of each group, for
    the muP line of the log."""
    weights = [n for n, p in model.named_parameters() if p.dim() >= 2]
    parts = []
    for group in ("input", "hidden", "output"):
        count = sum(1 for n in weights if groups[n] == group)
        parts.append(f"{group} {getattr(args, f'mup_init_{group}'):g} ({count} weights)")
    return ", ".join(parts)


def mup_depth_stacks(model, args):
    """{name prefix: (layers, count, base count)} of the encoder stack, its EMA
    copy and the forecaster stack, for the stacks that the model has."""
    base_enc = args.mup_base_num_encoder_layers or args.num_encoder_layers
    base_fc = args.mup_base_num_layers or args.num_layers
    wanted = {"transformer.encoder_layers": (args.num_encoder_layers, base_enc),
              "teacher_encoder_layers": (args.num_encoder_layers, base_enc),
              "transformer.layers": (args.num_layers, base_fc)}
    stacks = {}
    for name, (n, b) in wanted.items():
        try:
            layers = model.get_submodule(name)
        except AttributeError:
            continue
        if len(layers):
            stacks[name + "."] = (layers, n, b)
    return stacks


def resume_state(model, args):
    """The state dict of --resume, ready for a strict load (#421).

    A checkpoint from before --gru-input-bound holds no bound, so it takes
    the bound this command names. A checkpoint that trained with a bound
    must resume with the same one.
    """
    state = torch.load(args.resume, map_location=next(model.parameters()).device)
    trained = gru_input_bound_of(state)
    # The checkpoint holds the bound as float32: compare at that precision.
    if trained and trained != float(torch.tensor(args.gru_input_bound,
                                                 dtype=torch.float32)):
        raise SystemExit(f"{args.resume} trained with --gru-input-bound "
                         f"{trained:g}. Resume it with the same bound.")
    for key, value in model.state_dict().items():
        if key.endswith(".input_bound") and key not in state:
            state[key] = value
    return state


def save_snapshot(model, optimizer, path, step, best_gap, best_gap_step,
                  best_loss, best_loss_step, ema_loss=None, ema_gap=None,
                  hf_rows_consumed=0, synth_rows_consumed=0,
                  lr_schedule=None, spike_norms=None):
    # Rank-0 only — concurrent writers to one path corrupt the checkpoint.
    # Centralised here so every call site (NaN/periodic/best/final) is
    # covered. Params are kept in sync across ranks (broadcast at init +
    # averaged grads), so rank 0's state_dict is authoritative.
    if not is_main_process():
        return
    import numpy as _np
    torch.save(model.state_dict(), path)
    save_training_state(
        optimizer, path, step=step,
        best_val_ff=best_gap, best_step=best_gap_step,
        best_loss=best_loss, best_loss_step=best_loss_step,
        ema_loss=ema_loss, ema_gap=ema_gap,
        hf_rows_consumed=hf_rows_consumed,
        synth_rows_consumed=synth_rows_consumed,
        rng_state_torch=torch.get_rng_state(),
        rng_state_numpy=_np.random.get_state(),
        lr_schedule=lr_schedule,
        spike_norms=spike_norms,
    )
    print(f"  -> Saved {path}")


def _has_checkpoints(save_dir, run_name):
    import glob
    return len(glob.glob(os.path.join(save_dir, f"{run_name}_*.pth"))) > 0


def main_term_depth_gap(args):
    """Why the main contrastive term takes no rollout depth (#373), or None.

    A depth (`--train-rollout-depth k`) rides on the terms that tie f to h.
    Three settings leave the MAIN term with no such part, so every depth
    copy of it adds exactly zero. Returns the reason, naming the flag or the
    shape at fault. None means the term does take the depths.
    """
    if args.no_main_contrastive_loss:
        return "--no-main-contrastive-loss drops the main term"
    if args.loss_shape == "cosine_similarity_batch_rep_only":
        return (f"--loss-shape {args.loss_shape} is h-anchored end to end "
                "(L_rep only), so its depth copy is exactly zero")
    if (args.loss_shape == "cosine_similarity_batch_split_pred_rep"
            and args.pred_loss_weight == 0):
        return ("--pred-loss-weight 0 zeroes L_pred, the f-bearing half of "
                f"--loss-shape {args.loss_shape}")
    return None


def resolve_rollout_distances(args):
    """Check --train-rollout-distances and set the depth that it needs.

    Distance d is the copy at depth j = d - 1. The run composes the
    forecaster to depth k = max(d) - 1, and only the listed copies enter
    the loss (``drop_unlisted_depths``). A --train-rollout-depth of 0, the
    default, becomes k. A bad combination raises SystemExit, and the
    message names the problem. The flag off: nothing changes.
    """
    distances = args.train_rollout_distances
    if distances is None:
        return
    given = ",".join(map(str, distances))
    if distances[0] < 1:
        raise SystemExit(f"--train-rollout-distances {given}: each distance "
                         f"must be 1 or more. Got {distances[0]}.")
    if distances[0] != 1:
        raise SystemExit(f"--train-rollout-distances {given} must hold 1. "
                         "Distance 1 is depth 0, which enters every term.")
    depth = distances[-1] - 1
    if args.train_rollout_depth not in (0, depth):
        raise SystemExit(
            f"--train-rollout-depth {args.train_rollout_depth} does not match "
            f"--train-rollout-distances {given}: the largest distance, "
            f"{distances[-1]}, needs depth {depth}. Drop "
            f"--train-rollout-depth, or set it to {depth}.")
    if args.train_rollout_reduce in ("halving", "harmonic", "hill"):
        raise SystemExit(
            f"--train-rollout-reduce {args.train_rollout_reduce} weighs each "
            "copy by its place in the list. --train-rollout-distances leaves "
            "depths out of the list, so copy j would not get its weight. Use "
            "sum or mean.")
    if args.value_space_objective:
        raise SystemExit(
            "--train-rollout-distances keeps the copies of the latent terms "
            "at the listed distances, and --value-space-objective has no "
            "latent term (#415). Drop one of the two flags.")
    args.train_rollout_depth = depth


def check_rollout_hill(args):
    """Refuse --train-rollout-hill-scale and --train-rollout-hill-power
    without --train-rollout-reduce hill, and hill without both of them above
    0. A bad line raises SystemExit, and the message names the flag."""
    hill = args.train_rollout_reduce == "hill"
    for flag, value in (("--train-rollout-hill-scale",
                         args.train_rollout_hill_scale),
                        ("--train-rollout-hill-power",
                         args.train_rollout_hill_power)):
        if not hill and value is not None:
            raise SystemExit(
                f"{flag} sets a weight of --train-rollout-reduce hill, and "
                f"this run uses --train-rollout-reduce "
                f"{args.train_rollout_reduce}. Add --train-rollout-reduce "
                f"hill, or drop {flag}.")
        if hill and (value is None or not value > 0):
            raise SystemExit(
                f"--train-rollout-reduce hill needs {flag} above 0. Got "
                f"{value}. Copy j gets the weight 1 / (1 + (j / s)^p), and "
                "s and p have no default.")


def rollout_hill(args):
    """``(s, p)`` of --train-rollout-reduce hill, for the loss functions
    that read no training config (their argument ``depth_hill``). Both are
    None on a run of another reduction."""
    return (getattr(args, "train_rollout_hill_scale", None),
            getattr(args, "train_rollout_hill_power", None))


def kept_rollout_depths(args):
    """The depths j = d - 1 of --train-rollout-distances, depth 0 first, or
    None when the flag is off and every depth 0..k enters."""
    distances = getattr(args, "train_rollout_distances", None)
    return None if distances is None else [d - 1 for d in distances]


def term_depth_columns(args):
    """The losses CSV columns of the unweighted terms at each rollout
    depth: ``<term>_d<j>`` for each f-bearing term the run builds and each
    depth j that enters, term by term. A k = 0 run writes none: its one
    copy is the ``<term>`` column."""
    if not args.train_rollout_depth:
        return []
    depths = kept_rollout_depths(args) or range(args.train_rollout_depth + 1)
    main = not args.no_main_contrastive_loss
    built = (("l_pred", main and args.loss_shape == SPLIT_SHAPE
              and args.pred_loss_weight != 0),
             ("l_align", args.align_loss_weight > 0),
             ("l_joint", main and args.loss_shape == JOINT_TEACHER_SHAPE))
    return [f"{term}_d{j}" for term, on in built if on for j in depths]


def rollout_depth_has_no_consumer(args):
    """Whether NO term of this run can consume a rollout depth (#373).

    Three terms can: the main contrastive term (see
    :func:`main_term_depth_gap`), L_align, and the CPC auxiliary. SIGReg,
    L_rep and align_moco carry no f and enter once at any k. The value-space
    objective (#415) is a fourth: its depth j is a further forecast step, and
    it reads no f-to-h term at all.
    """
    if getattr(args, "value_space_objective", False):
        return False
    return (main_term_depth_gap(args) is not None
            and args.align_loss_weight <= 0
            and args.cpc_infonce_weight <= 0)


def keeps_gradient_without_rep(args):
    """Whether this run still trains after L_rep's weight reaches 0.0 (#409).

    L_rep is the whole main loss of `cosine_similarity_batch_rep_only` and
    half of `..._split_pred_rep`. Every other term of the objective is an
    add-on the training script attaches: L_pred, L_align, the CPC auxiliary,
    align_moco and the two SIGReg terms. A run that keeps none of them at a
    weight above 0 has nothing left to differentiate at the end of the ramp.
    """
    if (args.loss_shape == "cosine_similarity_batch_split_pred_rep"
            and args.pred_loss_weight > 0):
        return True
    return (args.align_loss_weight > 0
            or args.cpc_infonce_weight > 0
            or args.align_moco_loss_weight > 0
            or (args.sigreg_embedding and args.sigreg_embedding_weight > 0)
            or (args.sigreg_encoding and args.sigreg_encoding_weight > 0)
            or (args.sigreg_forecast and args.sigreg_forecast_weight > 0))


# The flags a value-space run reads (#415), by argparse dest. The run refuses
# every other flag its command line NAMES, whatever the value: the
# contrastive loss and every knob of it, the teacher and its EMA, SIGReg, the
# CPC auxiliary, and --grad-clip, which the Moirai recipe does not use. The
# run reads none of them, so none leaves a trace in the file names, the CSV
# columns or the log lines, and a copied contrastive line would train
# unnoticed. A flag added to the trainer later is refused here until it is
# listed.
VALUE_SPACE_FLAGS = frozenset((
    # The run: the device, the clock, the names, the saves, the diagnostics.
    "device", "total_steps", "save_dir", "run_name", "resume", "log_every",
    "save_every", "extra_save_steps", "traj_save_every", "ema_decay",
    "latent_drift_probe", "latent_drift_probe_every",
    "latent_drift_probe_batch_size", "latent_drift_probe_seed",
    "log_attn_amplitude", "log_attn_amplitude_every",
    # The optimizer and the rate schedule.
    "batch_size", "lr", "lr_final", "lr_cosine_steps", "lr_warmup_steps",
    "lr_decay_shape", "lr_decay_start", "lr_half_life",
    "mup_base_d_model", "mup_base_n_heads",
    "mup_init_input", "mup_init_hidden", "mup_init_output", "mup_attn_mult",
    "mup_base_num_layers", "mup_base_num_encoder_layers", "mup_depth_alpha",
    "grad_clip", "weight_decay", "adam_beta1", "adam_beta2", "seed",
    # The data.
    "hf_repo", "hf_path", "split", "mix_ratio", "crossfade_ratio",
    "crossfade_triplets", "crossfade_triplets_on_top", "synth_seed",
    "synth_kind", "enable_pulse",
    "seas_heavy", "more_primitives", "env_gain_max", "t_raw", "n_channels",
    "mixup_p", "mixup_alpha", "gift_pretrain", "gift_pretrain_index",
    "gift_pretrain_root", "crossfade_parents",
    # The body and the input head.
    "d_model", "n_heads", "num_layers", "num_encoder_layers",
    "forecaster_d_model", "forecaster_n_heads", "forecaster_kind",
    "encoder_type", "enc_num_layers", "enc_nhead", "enc_ffn_mult",
    "enc_dropout", "enc_depthwise_conv", "enc_chunk_size",
    "enc_no_grad_ckpt", "encoder_dropkey", "encoder_dropkey_share_heads",
    "encoder_dropkey_share_layers", "depthwise_conv",
    "deprecated_depthwise_conv", "qk_norm", "attn_out_norm",
    "residual_dtype", "attn_dtype", "ffn_dtype", "conv_dtype",
    "patch_emb_dtype", "rev_norm_kind", "rev_norm_span", "patch_stats",
    "freq_emb_dim", "seasonality_emb_dim", "freq_vocab", "meanstd_z_max",
    "gru_input_bound", "skip_nan_samples", "skip_spike_samples",
    "patch_rms_weight",
    # The objective.
    "value_space_objective", "train_rollout_depth", "train_rollout_reduce",
    "keep_start_window_targets",
    # One patch encoder and one value head per patch size (#417).
    "multi_patch_sizes",
))


def named_on_command_line(argv=None):
    """The dests the command line NAMES, whatever values it gives them.

    A flag given at its default leaves no trace in the parsed namespace, so a
    check that reads values cannot see it. This parse gives no flag a
    default, so only the named ones come back. argparse resolves an
    abbreviated flag here as it does in the real parse.
    """
    probe = build_parser()
    for action in probe._actions:
        action.default = argparse.SUPPRESS
        action.required = False
    named, _ = probe.parse_known_args(argv)
    return set(vars(named))


def value_space_conflicts(argv=None):
    """The flags this command line names that a value-space run does not
    read (#415), in the parser's order."""
    unread = named_on_command_line(argv) - VALUE_SPACE_FLAGS
    return [action.option_strings[0] for action in build_parser()._actions
            if action.dest in unread]


def check_crossfade_parents(args):
    """Refuse --crossfade-parents all out of the mix of #489."""
    if args.crossfade_parents == "all" and not (
            args.synth_kind == "composite" and args.crossfade_ratio > 0
            and args.crossfade_triplets == 0):
        raise SystemExit("--crossfade-parents all needs --synth-kind composite "
                         "and --crossfade-ratio above 0, and it takes no "
                         "--crossfade-triplets (#489).")


def check_gift_pretrain(args):
    """Refuse a #419 command line that cannot mean what it says."""
    if not args.gift_pretrain:
        if args.gift_pretrain_index or args.gift_pretrain_root:
            raise SystemExit("--gift-pretrain-index and --gift-pretrain-root "
                             "read the GiftEvalPretrain stream; add "
                             "--gift-pretrain.")
        return
    if args.hf_repo or args.hf_path:
        raise SystemExit("--gift-pretrain replaces --hf-repo and --hf-path. "
                         "Drop them.")
    if args.rev_norm_kind not in ("ewma", "meanstd"):
        raise SystemExit("--gift-pretrain pads short series with zeros, and "
                         "only the EWMA normaliser and the mean/std scaling "
                         "skip the padding. Use --rev-norm-kind ewma or "
                         "meanstd.")
    gap = None if args.value_space_objective else gift_contrastive_gap(args)
    if gap:
        raise SystemExit(f"--gift-pretrain keeps the zero padding out of "
                         f"every loss term it trains, and {gap} takes no "
                         f"padding mask (#419).")


def gift_contrastive_gap(args):
    """The first contrastive setting of this run that cannot skip the zero
    padding (#419), or None. Masked: the rep_only L_rep with or without MoCo
    keys, L_pred and L_rep of the split shape with or without MoCo
    negatives and keys (#412), the joint teacher fraction, L_align (in the
    loss or alone), the matched CPC auxiliary and both SIGReg terms."""
    if (not args.no_main_contrastive_loss
            and args.loss_shape not in ROW_MASK_SHAPES):
        return f"--loss-shape {args.loss_shape}"
    if args.align_moco_loss_weight > 0:
        return "--align-moco-loss-weight"
    if args.cpc_infonce_weight > 0 and args.cpc_infonce_negs != "matched":
        return f"--cpc-infonce-negs {args.cpc_infonce_negs}"
    if args.subtract_contrastive_floor:
        return "--subtract-contrastive-floor"
    return None


def moirai_contrastive(args):
    """True for a contrastive run that keeps a part of the Moirai copy
    (#412): the mean/std scaling, several patch sizes or the row drop. Such
    a run trains the contrastive objective by row (``contrastive_objective``)."""
    return (not args.value_space_objective
            and (args.rev_norm_kind == "meanstd"
                 or args.multi_patch_sizes is not None
                 or args.skip_nan_samples))


def row_mask_refusal(flag, args):
    """Why ``flag`` cannot run on this objective (#412), or None.

    The value-space objective reads each row on its own. The contrastive
    objective takes the Moirai parts by row, through the masks of #419, so
    each of its terms must take one: L_rep of the rep_only shape, with or
    without MoCo keys, L_pred and L_rep of the split shape, the joint
    teacher fraction, L_align, the matched CPC auxiliary and SIGReg.
    """
    if args.value_space_objective:
        return None
    gap = gift_contrastive_gap(args)
    if gap is None:
        return None
    return (f"{flag} reaches the contrastive objective by row (#412), and "
            f"{gap} takes no row mask. Use --value-space-objective, or the "
            f"contrastive terms that take one: --loss-shape "
            f"{' or '.join(ROW_MASK_SHAPES)}, with their add-ons.")


def check_patch_stats(args):
    """Refuse --patch-stats where its statistics cannot be right (#419,
    #421, #412 review). They come from the normaliser of the whole batch:
    the zero padding moves them, a row group of one patch size or a dropped
    row reads the statistics of other rows, and the mean/std scaling has
    one statistic per window."""
    if args.patch_stats == "none":
        return
    clash = [flag for flag, on in (
        ("--gift-pretrain", args.gift_pretrain),
        ("--rev-norm-kind meanstd", args.rev_norm_kind == "meanstd"),
        ("--multi-patch-sizes", args.multi_patch_sizes is not None),
        ("--skip-nan-samples", args.skip_nan_samples)) if on]
    if clash:
        raise SystemExit(f"--patch-stats {args.patch_stats} does not run with "
                         f"{', '.join(clash)}. Use --patch-stats none.")


def check_contrastive_rows(args):
    """Refuse a contrastive run by row (#412) this trainer cannot run."""
    if not moirai_contrastive(args):
        return
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("The contrastive objective by row (#412) runs its "
                         "patch-size groups on one rank. Run it on one GPU.")
    if args.forecaster_kind != "transformer":
        raise SystemExit("The contrastive objective by row (#412) needs the "
                         "single transformer forecaster; got "
                         f"--forecaster-kind {args.forecaster_kind}.")


def check_patch_rms(args):
    """Refuse --patch-rms-weight where no GRU patch encoder bank runs."""
    if args.patch_rms_weight == 0:
        return
    if args.patch_rms_weight < 0:
        raise SystemExit("--patch-rms-weight is a weight: 0 or more.")
    if not (args.value_space_objective and args.multi_patch_sizes
            and args.encoder_type == "gru" and args.n_channels == 1):
        raise SystemExit("--patch-rms-weight reads the GRU patch encoders of "
                         "the multi-patch value-space objective, on one "
                         "channel (#421). Add --value-space-objective, "
                         "--multi-patch-sizes, --encoder-type gru and "
                         "--n-channels 1.")


def check_start_window_targets(args):
    """Refuse --keep-start-window-targets where no value objective runs."""
    if args.keep_start_window_targets and not args.value_space_objective:
        raise SystemExit("--keep-start-window-targets keeps targets of the "
                         "value objective (#462). Add "
                         "--value-space-objective.")


def check_skip_nan(args):
    """Refuse --skip-nan-samples where a row cannot leave every term."""
    if args.skip_spike_samples > 0 and not args.skip_nan_samples:
        raise SystemExit("--skip-spike-samples uses the row search of "
                         "--skip-nan-samples. Add --skip-nan-samples.")
    if not args.skip_nan_samples:
        return
    refusal = row_mask_refusal("--skip-nan-samples", args)
    if refusal:
        raise SystemExit(refusal)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("--skip-nan-samples runs extra passes on one rank "
                         "only, and a distributed run waits for all ranks.")
    if os.environ.get("CF_NAN_DEBUG") == "1":
        raise SystemExit("CF_NAN_DEBUG=1 stops the run at the first NaN, and "
                         "--skip-nan-samples goes on without the bad rows. "
                         "Use one of them.")


def check_mean_std(args):
    """Refuse the mean/std scaling (#421) where no split can be drawn.

    Its statistics read the context before a split. The value-space
    objective and the contrastive objective by row (#412) draw one per
    window. Every other contrastive run would scale each window by its
    whole length, future values included.
    """
    if args.rev_norm_kind == "meanstd":
        refusal = row_mask_refusal("--rev-norm-kind meanstd", args)
        if refusal:
            raise SystemExit(refusal)
    if ("meanstd_z_max" in named_on_command_line()
            and args.rev_norm_kind != "meanstd"):
        raise SystemExit("--meanstd-z-max filters the windows of "
                         "--rev-norm-kind meanstd (#421). Add it, or drop "
                         "the flag.")
    if args.meanstd_no_leak and (args.rev_norm_kind != "meanstd"
                                 or args.value_space_objective):
        raise SystemExit("--meanstd-no-leak draws the context of "
                         "--rev-norm-kind meanstd for the contrastive "
                         "objective (#482). Add --rev-norm-kind meanstd, or "
                         "drop the flag.")
    if args.meanstd_z_max < 0:
        raise SystemExit("--meanstd-z-max is 0 (off) or a positive bound.")
    if args.gru_input_bound < 0:
        raise SystemExit("--gru-input-bound is 0 (off) or a positive bound.")
    if args.gru_input_bound and args.encoder_type != "gru":
        raise SystemExit("--gru-input-bound bounds the input of the GRU patch "
                         "encoder. Use --encoder-type gru, or drop it.")


def run_tau(args):
    """The tau of the run: --tau, else the 0.07 of LOSS_SPEC."""
    return 0.07 if args.tau is None else args.tau


# The refusals of the joint teacher fraction: each reason, and the test of
# the command line that sets it off.
JOINT_TEACHER_REFUSALS = (
    ("no EMA teacher. Every h key and target comes from the teacher: add "
     "--ema-embedding and/or --ema-encoder",
     lambda a: not (a.ema_embedding or a.ema_encoder)),
    ("--multi-patch-sizes. The fraction runs on one patch size",
     lambda a: a.multi_patch_sizes is not None),
    ("WORLD_SIZE > 1. The fraction runs in one process",
     lambda a: int(os.environ.get("WORLD_SIZE", "1")) > 1),
    ("--subtract-contrastive-floor. The fraction has no floor",
     lambda a: a.subtract_contrastive_floor),
    ("--pos-in-denominator. The positives are always in the denominator",
     lambda a: a.pos_in_denominator),
    ("--moco-negatives or --moco-rep-keys. The keys always come from the "
     "teacher",
     lambda a: a.moco_negatives or a.moco_rep_keys),
    ("--rep-loss-weight other than 1, or --rep-loss-weight-end. The "
     "fraction has weight 1 and reads no rep weight",
     lambda a: a.rep_loss_weight != 1.0 or a.rep_loss_weight_end is not None),
    ("--pred-loss-weight other than 1. The fraction has weight 1",
     lambda a: a.pred_loss_weight != 1.0),
    ("--tau-rep with a value other than --tau. One tau divides every pair",
     lambda a: a.tau_rep is not None and a.tau_rep != run_tau(a)),
    ("--forecaster-kind other than transformer. The fraction reads one "
     "forecast per position",
     lambda a: a.forecaster_kind != "transformer"),
    ("XSHH_ALLT_FUSED=1 or XSHH_ALLT_SHARD=1. These kernels take no "
     "padding mask",
     lambda a: "1" in (os.environ.get("XSHH_ALLT_FUSED"),
                       os.environ.get("XSHH_ALLT_SHARD"))),
)


def check_joint_teacher(args):
    """Refuse at start-up a command line that the joint teacher fraction
    cannot run. The message lists every clash."""
    if args.loss_shape != JOINT_TEACHER_SHAPE:
        return
    clashes = [why for why, test in JOINT_TEACHER_REFUSALS if test(args)]
    if clashes:
        raise SystemExit(f"--loss-shape {JOINT_TEACHER_SHAPE} does not run "
                         "with this command line:\n  - "
                         + "\n  - ".join(clashes))


def step_start_mask(args, model, target_mask):
    """``[B, T_raw, C]`` bool, the ``start_mask`` of the step inputs: the
    values whose patch no term may take as the next patch of an anchor
    (``group_padding``). Under --meanstd-no-leak (#482) the context:
    an anchor whose next patch starts in it reads statistics of its target.
    Else the first window of the EWMA, or None."""
    if args.meanstd_no_leak:
        return ~target_mask
    return getattr(model.rev_norm, "start_mask", None)


def no_target_windows(args, target_mask):
    """``[B, 1, C]`` bool, the ``no_target`` of the step inputs: the windows
    that no term may read (``group_padding``), or None. Under
    --meanstd-no-leak (#482) a window with no target after its context:
    no patch of it starts after the context, so no anchor of it may enter a
    term, and none of its latents may enter one as a key or a sample (#475:
    the rule holds for every term). None on every other run."""
    if not args.meanstd_no_leak:
        return None
    return ~target_mask.any(dim=1, keepdim=True)


def contrastive_padding(model, args):
    """``[B, T, C]``: the patches of the batch the model has just normalised
    which no contrastive term may read: the zero padding (#419), and the
    patches whose next patch starts in the EWMA's first window
    (start_window_anchors). None when the run pads nothing, or trains the
    value objective, which masks its own."""
    if not args.gift_pretrain or args.value_space_objective:
        return None
    pad = patch_padding(model.rev_norm.pad_mask, model.W)
    start = getattr(model.rev_norm, "start_mask", None)
    return pad if start is None else pad | start_window_anchors(start, model.W)


def forecaster_depths(model, f_lat, o_lat, args, pad=None, raw=False):
    """f^(1) .. f^(k) of the forward output ``f_lat`` (#373): the one place
    the trainer composes the forecaster on its own output, for the whole
    batch and for each patch-size group (#412). Under
    --train-rollout-feedback normalised each copy goes back in at the mean
    norm of the encoder latents ``o_lat`` of its window, over the patches
    that ``pad`` does not mark (window_latent_norm). ``raw`` returns
    ``(depths, raw_depths)``, with the depths before the latent sphere.
    Under --train-rollout-distances each depth that the list leaves out is
    None in both lists (``drop_unlisted_depths``), here and nowhere else,
    so every term reads the same kept depths."""
    scale = (window_latent_norm(o_lat, pad)
             if args.train_rollout_feedback == "normalised"
             and args.train_rollout_depth > 0 else None)
    raw_kwarg = {"return_raw": True} if raw else {}
    depths = rollout_forecaster_latents(model, f_lat, args.train_rollout_depth,
                                        scale=scale, **raw_kwarg)
    if raw:
        return tuple(drop_unlisted_depths(d, args) for d in depths)
    return drop_unlisted_depths(depths, args)


def drop_unlisted_depths(depths, args):
    """``depths`` (f^(1) .. f^(k)) with None in place of each f^(j) whose
    distance j + 1 is not in --train-rollout-distances. The chain composed
    every depth, so a kept depth carries the gradient of the whole chain.
    The list keeps its length k. The flag off: ``depths`` as it is."""
    kept = kept_rollout_depths(args)
    if kept is None:
        return depths
    return [f if j in kept else None for j, f in enumerate(depths, start=1)]


def zero_padding(model):
    """``[B, T, C]``: the zero-padded patches (#419) of the batch the model
    has just normalised, or None when the run pads nothing."""
    pad = getattr(model.rev_norm, "pad_mask", None)
    return None if pad is None else patch_padding(pad, model.W)


def value_diagnostic_padding(model, inputs):
    """``[n, T, C]``: the padded patches of the rows whose latents the value
    objective returns for the diagnostics (#419, #417), or None."""
    pad, sizes = inputs["pad_mask"], inputs["sample_sizes"]
    if pad is None:
        return None
    if sizes is None:
        return patch_padding(pad, model.W)
    size, rows = diagnostic_rows(sizes, model.W)
    return patch_padding(pad[rows.to(pad.device)], size)


def clean_rows(pad_patches, n):
    """The rows the step diagnostics read: those with no padded patch
    (#419). A padded patch has a near-constant latent, which biases ff, the
    AUC and the dimension usage. Every row when nothing is padded, or when
    fewer than two rows are clean."""
    if pad_patches is None:
        return slice(None)
    keep = ~pad_patches.reshape(n, -1).any(dim=1)
    return keep if int(keep.sum()) >= 2 else slice(None)


def real_positions(latent, pad_patches):
    """The ``[N, H]`` vectors of the real positions of a ``[B, T, C, H]``
    latent (#419), or the latent itself when nothing is padded."""
    return latent if pad_patches is None else latent[~pad_patches]


@torch.no_grad()
def tau_reference(f_lat, o_lat, pad_patches, args, teacher=None):
    """The ``loss_tau_ref`` column: the main contrastive loss at a fixed
    τ = 0.07, with no gradient. Comparable across runs whatever --tau or
    --learnable-tau says.

    It is a proper normalized InfoNCE (positive in the numerator and the
    denominator), so the column is always 0 or more, unlike the training
    loss, whose negatives-only form goes negative once the positives
    separate. The split shapes (#374) take no such flag: their L_pred is
    normalized already, and their own default at τ = 0.07 is the reference.
    It stays a pure student-side reference: no L_align, no floor, no MoCo
    keys or negatives. Depth 0 only, on a --train-rollout-depth run too
    (#373), so one curve compares across k. It skips the padding as the
    loss does, where its shape can (#419). The split shape takes its masked
    terms for that (#412). The joint teacher fraction has teacher keys by
    definition, so its reference is its depth-0 fraction on ``teacher``.
    """
    tau = torch.tensor(0.07, device=f_lat.device, dtype=f_lat.dtype)
    if args.loss_shape == JOINT_TEACHER_SHAPE:
        return joint_teacher_term(
            f_lat.detach(), o_lat.detach(), LOSS_SPEC, pad_patches,
            teacher_original_latent=teacher, tau_override=tau).item()
    if pad_patches is not None and args.loss_shape == SPLIT_SHAPE:
        ref = (pred_term(f_lat.detach(), o_lat.detach(), LOSS_SPEC,
                         pad_patches, tau_override=tau, moco_negatives=False)
               + rep_only_term(o_lat.detach(), LOSS_SPEC, pad_patches,
                               tau_override=tau, moco_rep_keys=False))
        return ref.item()
    pos_in_denom = args.loss_shape not in (
        "cosine_similarity_batch_split_pred_rep",
        "cosine_similarity_batch_rep_only")
    ref = contrastive_latent_loss(
        (f_lat.detach(), o_lat.detach()), validation=False, spec=LOSS_SPEC,
        tau_override=tau,
        include_positive_in_denominator=pos_in_denom, align_loss_weight=0.0,
        subtract_contrastive_floor=False, moco_negatives=False,
        moco_rep_keys=False, train_rollout_depth=0,
        pad_patches=(pad_patches if args.loss_shape ==
                     "cosine_similarity_batch_rep_only" else None))
    return ref.item()


def configure_loss_spec(args):
    """Set the run-level keys of ``LOSS_SPEC`` from the command line
    (LOSS_SPEC is a module-level default)."""
    LOSS_SPEC.train_configuration["loss_shape"] = args.loss_shape
    LOSS_SPEC.train_configuration["include_positive_in_denominator"] = args.pos_in_denominator
    LOSS_SPEC.train_configuration["stopgrad_positive_h"] = args.stopgrad_positive_h
    LOSS_SPEC.train_configuration["align_loss_weight"] = args.align_loss_weight
    LOSS_SPEC.train_configuration["align_target"] = args.align_target
    LOSS_SPEC.train_configuration["subtract_contrastive_floor"] = args.subtract_contrastive_floor
    LOSS_SPEC.train_configuration["moco_negatives"] = args.moco_negatives
    LOSS_SPEC.train_configuration["moco_rep_keys"] = args.moco_rep_keys
    LOSS_SPEC.train_configuration["pred_loss_weight"] = args.pred_loss_weight
    LOSS_SPEC.train_configuration["rep_loss_weight"] = args.rep_loss_weight
    LOSS_SPEC.train_configuration["train_rollout_depth"] = args.train_rollout_depth
    LOSS_SPEC.train_configuration["train_rollout_reduce"] = args.train_rollout_reduce
    LOSS_SPEC.train_configuration["train_rollout_hill_scale"] = args.train_rollout_hill_scale
    LOSS_SPEC.train_configuration["train_rollout_hill_power"] = args.train_rollout_hill_power
    # The record of the run: the loss reads the kept depths off the None
    # entries of its depth list (``drop_unlisted_depths``), not off this key.
    LOSS_SPEC.train_configuration["train_rollout_distances"] = args.train_rollout_distances
    if args.tau is not None:
        LOSS_SPEC.train_configuration["contrastive_divergence_temperature"] = args.tau
    if args.tau_rep is not None:
        # #379 — separate temperature for the L_rep term of split shapes.
        # When unset the loss code falls back to `tau` (see src/loss.py's
        # split_pred_rep / rep_only branches), preserving historical
        # objectives byte-for-byte.
        LOSS_SPEC.train_configuration["contrastive_divergence_temperature_rep"] = args.tau_rep


def main_contrastive_term(lat, args, rep_w_now, tau, pad_patches, terms):
    """The main contrastive loss of one forward, or L_align alone under
    --no-main-contrastive-loss. ``rep_w_now`` is the L_rep weight of the
    step (#409). ``terms`` receives the unweighted terms the loss computes.
    The split shape on a padded batch runs its masked terms (#412). The
    joint teacher fraction runs its own function, padding or not."""
    if args.no_main_contrastive_loss:
        return lat.f.new_zeros(()) + align_term(lat, args, pad_patches)
    if args.loss_shape == JOINT_TEACHER_SHAPE:
        return joint_term(lat, args, tau, pad_patches, terms)
    if pad_patches is not None and args.loss_shape == SPLIT_SHAPE:
        return split_masked_term(lat, args, rep_w_now, tau, pad_patches,
                                 terms)
    # --align-loss-kind l2_raw: the loss reads no raw f, so its cosine
    # add-on is off and L_align runs beside it, depths and reduction alike.
    l2_raw = args.align_loss_kind == "l2_raw"
    loss = contrastive_latent_loss(
        (lat.f, lat.o), validation=False, spec=LOSS_SPEC,
        tau_override=tau, teacher_original_latent=lat.teacher,
        rollout_latents=lat.rollout, rep_loss_weight=rep_w_now,
        term_out=terms, pad_patches=pad_patches,
        align_loss_weight=0.0 if l2_raw else None)
    if l2_raw:
        loss = loss + align_term(lat, args, pad_patches, terms)
    return loss


def split_masked_term(lat, args, rep_w, tau, pad_patches, terms):
    """The split shape on a padded batch of one patch size (#412): L_pred
    (``pred_term``), L_rep with its MoCo keys (``rep_only_term``) and
    L_align, each without the padding. ``contrastive_latent_loss`` takes no
    padding mask for this shape."""
    loss = pred_term(lat.f, lat.o, LOSS_SPEC, pad_patches, tau_override=tau,
                     teacher_original_latent=lat.teacher,
                     rollout_latents=lat.rollout,
                     depth_reduce=args.train_rollout_reduce, term_out=terms)
    loss = loss + rep_only_term(
        lat.o, LOSS_SPEC, pad_patches, tau_override=tau,
        teacher_original_latent=lat.teacher, rep_loss_weight=rep_w,
        term_out=terms)
    return loss + align_term(lat, args, pad_patches, terms)


def joint_term(lat, args, tau, pad_patches, terms):
    """The joint teacher fraction of one forward with its rollout depths
    (``joint_teacher_term``), at weight 1, and L_align when it is on.
    ``contrastive_latent_loss`` does not take the shape."""
    loss = joint_teacher_term(
        lat.f, lat.o, LOSS_SPEC, pad_patches,
        teacher_original_latent=lat.teacher, rollout_latents=lat.rollout,
        tau_override=tau, depth_reduce=args.train_rollout_reduce,
        term_out=terms)
    return loss + align_term(lat, args, pad_patches, terms)


def align_term(lat, args, pad_patches, terms=None):
    """L_align of one forward, weighted, with its rollout depths (#373), or
    0.0 when it is off. ``terms`` receives its unweighted depth-0 value."""
    if args.align_loss_weight <= 0:
        return 0.0
    # #388: `raise`, not `assert`, so `python -O` cannot fall back to the
    # student target, the #382 defect --align-target teacher removes.
    if args.align_target == "teacher" and lat.teacher is None:
        raise SystemExit("--align-target teacher but no teacher latents at "
                         "the loss call. Falling back to the student target "
                         "is the #382 defect this flag removes.")
    target = lat.teacher if args.align_target == "teacher" else None
    f, depths = align_inputs(lat, args)
    return align_loss(
        f, lat.o, args.align_loss_weight, target_latent=target,
        rollout_latents=depths, depth_reduce=args.train_rollout_reduce,
        depth_hill=rollout_hill(args), pad_patches=pad_patches,
        term_out=terms, kind=args.align_loss_kind)


def align_inputs(lat, args):
    """``(f, depths)``: what L_align reads. The forecaster output and its
    rollout depths, before the latent sphere under --align-loss-kind
    l2_raw."""
    if args.align_loss_kind == "l2_raw":
        return lat.f_raw, lat.rollout_raw
    return lat.f, lat.rollout


def align_moco_term(lat, args, tau):
    """The #374 arm 6 MoCo alignment, weighted, or None when it is off."""
    if args.align_moco_loss_weight <= 0:
        return None
    if lat.teacher is None:
        raise SystemExit("--align-moco-loss-weight > 0 requires an EMA "
                         "teacher (--ema-encoder). teacher_o_lat is None.")
    tau_am = float(tau.detach()) if tau is not None else args.tau
    return align_moco_loss(lat.o, lat.teacher, tau=tau_am,
                           weight=args.align_moco_loss_weight)


def cpc_aux_term(model, lat, args, pad_patches):
    """The CPC InfoNCE auxiliary (#344), unweighted, or None when off."""
    if args.cpc_infonce_weight <= 0:
        return None
    if args.cpc_infonce_negs == "matched":
        return cpc_infonce_aux_loss(
            lat.f, lat.o, model.cpc_w1, rollout_latents=lat.rollout,
            depth_reduce=args.train_rollout_reduce,
            depth_hill=rollout_hill(args), pad_patches=pad_patches)
    return cpc_infonce_all_loss(
        lat.f, lat.o, model.cpc_w1,
        marginal_only=(args.cpc_infonce_negs == "cross"),
        rollout_latents=lat.rollout, depth_reduce=args.train_rollout_reduce,
        depth_hill=rollout_hill(args))


def raw_forecast(lat):
    """f before the latent sphere, which SIGReg on f reads as it reads e and
    h raw. ``lat.f`` when the latents carry no raw f: without the sphere
    the two are the same."""
    f_raw = getattr(lat, "f_raw", None)
    return lat.f if f_raw is None else f_raw


def sigreg_scale(args, size: int) -> float:
    """The factor SIGReg reads a latent of ``size`` features with
    (--sigreg-latent-scale)."""
    value = args.sigreg_latent_scale
    return 1.0 / math.sqrt(size) if value == "inv_sqrt_d" else float(value)


def sigreg_term(latent, args, pad_patches):
    """SIGReg (#355) on the real positions of one latent, unweighted, read
    at the scale of --sigreg-latent-scale."""
    real = real_positions(latent, pad_patches)
    scale = sigreg_scale(args, real.shape[-1])
    return sigreg_loss(real if scale == 1.0 else scale * real, M=args.sigreg_m,
                       T_knots=args.sigreg_t_knots,
                       n_chunk=args.sigreg_n_chunk,
                       legacy_window=args.sigreg_legacy_window)


def no_contrastive_values():
    """The add-on values of a step that computes none of them."""
    return dict(terms={}, align_moco=float("nan"), cpc_aux=float("nan"),
                sigreg_e=float("nan"), sigreg_h=float("nan"),
                sigreg_f=float("nan"))


def contrastive_terms(model, lat, args, rep_w, tau, pad_patches):
    """The contrastive objective of one forward, in the trainer's order: the
    main loss (or L_align alone), align_moco, the CPC auxiliary, then SIGReg
    on e and on h.

    ``lat`` holds the latents ``f``, ``o``, ``teacher``, ``e`` and
    ``rollout``. ``tau`` is the learnable temperature, None for the spec's.
    Returns ``(loss, values)``: ``values["terms"]`` holds the unweighted
    L_pred / L_rep / L_align the loss computed, with the copy of each
    rollout depth, and each add-on its value (NaN when it is off).
    """
    values = no_contrastive_values()
    loss = main_contrastive_term(lat, args, rep_w, tau, pad_patches,
                                 values["terms"])
    moco = align_moco_term(lat, args, tau)
    if moco is not None:
        loss = loss + moco
        values["align_moco"] = moco.item()
    cpc = cpc_aux_term(model, lat, args, pad_patches)
    if cpc is not None:
        loss = loss + args.cpc_infonce_weight * cpc
        values["cpc_aux"] = cpc.item()
    for on, weight, key, latent in (
            (args.sigreg_embedding, args.sigreg_embedding_weight, "sigreg_e",
             lat.e),
            (args.sigreg_encoding, args.sigreg_encoding_weight, "sigreg_h",
             lat.o),
            (args.sigreg_forecast, args.sigreg_forecast_weight, "sigreg_f",
             raw_forecast(lat))):
        if on:
            term = sigreg_term(latent, args, pad_patches)
            loss = loss + weight * term
            values[key] = term.item()
    return loss, values


def gift_rows(args, C, position):
    """The factory of GiftEvalPretrain streams the mixed loaders call (#419).

    ``position`` is the count of real rows the run consumed, rank offset
    included. The stream's seed is ``[--seed, position]``, so a resumed leg
    and every rank draw their own windows.
    """
    from src.gift_pretrain import stream_factory
    return stream_factory([args.seed, position], C, args.freq_vocab,
                          args.gift_pretrain_index, args.gift_pretrain_root)


def safe_run_name(save_dir, run_name):
    if not _has_checkpoints(save_dir, run_name):
        return run_name
    n = 2
    while True:
        candidate = f"{run_name}_r{n}"
        if not _has_checkpoints(save_dir, candidate):
            print(f"  [checkpoint] Branching to '{candidate}'.")
            return candidate
        n += 1


class CSVLogger:
    def __init__(self, path, flush_every=100, tau_ref_column=True,
                 rollout_depth=0, depth_column_prefix="cos_err_d",
                 dropped_column=False, nan_column=False, rms_column=False,
                 sigreg_f_column=False, depth_columns=None,
                 joint_column=False, term_depth_columns=()):
        self.path = path
        # term_depth_columns: the names of the trailing columns of the
        # unweighted terms at each rollout depth (the function
        # `term_depth_columns`). The last columns, so the columns of every
        # other run keep their place.
        self.term_depth_columns = list(term_depth_columns)
        # sigreg_f_column: a trailing `sigreg_f` column, the SIGReg term on
        # the forecaster output (--sigreg-forecast). Last, so the columns of
        # every other run keep their place.
        self.sigreg_f_column = bool(sigreg_f_column)
        # joint_column: a trailing `l_joint` column, the depth-0 copy of the
        # joint teacher fraction, unweighted. Only a run of that shape
        # writes it, so every other CSV keeps its schema.
        self.joint_column = bool(joint_column)
        # dropped_column (#421): a trailing `meanstd_dropped` column, the
        # share of the step's windows the mean/std filter dropped. Only a
        # run with --meanstd-z-max on writes it, so every other CSV keeps
        # its schema.
        self.dropped_column = bool(dropped_column)
        # nan_column (#421): a trailing `nan_dropped` column, the rows that
        # --skip-nan-samples dropped at the step (-1: the step was skipped).
        self.nan_column = bool(nan_column)
        # rms_column (#421): a trailing `patch_rms` column, the mean RMS of
        # the vectors the patch encoders feed their LayerNorm.
        self.rms_column = bool(rms_column)
        self.flush_every = flush_every
        # rollout_depth (#373): k > 0 adds one `cos_err_dj` column per depth
        # j = 0..k, the per-depth forecast error 1 − cos(f^(j)_t, h_{t+1+j}).
        # A k = 0 run writes no such column — its depth-0 curve is 1 − ff.
        self.rollout_depth = int(rollout_depth)
        # depth_columns: the depths j that get a column. None: every depth
        # 0..k. --train-rollout-distances gives the kept depths d - 1 only.
        self.depth_columns = (list(range(self.rollout_depth + 1))
                              if depth_columns is None
                              else list(depth_columns))
        # What the per-depth columns measure. `cos_err_d*` is #373's latent
        # error 1 - cos(f^(j)_t, h_{t+1+j}). a value-space run (#415) writes
        # `val_err_d*`, the pinball loss of depth j against the actual
        # values. One name per quantity, so no reader has to know the
        # objective to read the column.
        self.depth_column_prefix = depth_column_prefix
        # tau_ref_column: when True, the CSV gains a `loss_tau_ref` column
        # (positioned right after `loss`) carrying the τ=0.07 reference loss
        # — same loss recomputed under torch.no_grad() with a fixed canonical
        # τ. Comparable across runs regardless of --tau / --learnable-tau.
        self.tau_ref_column = bool(tau_ref_column)
        self._buffer = []
        # Rank-0 only: non-main ranks must not open/write the shared CSV
        # (truncation race / duplicate rows). log/flush/close become no-ops.
        self._enabled = is_main_process()
        if not self._enabled:
            self._file = None
            self._writer = None
            return
        self._file = open(path, "a", newline="")
        self._writer = csv.writer(self._file)
        header = ["step", "loss"]
        if self.tau_ref_column:
            header.append("loss_tau_ref")
        # gap_ratio = (1 - ff) / (1 - fp): forecast-vs-future gap
        # normalized by past-vs-future gap. ff -> 1 (perfect forecast)
        # and fp -> 0 (decorrelated past) drive this toward 0. Lower is
        # better. Sits next to `gap = ff - fp` so the two are read together.
        header += ["gap", "gap_ratio", "ff", "fp", "tp", "cross_batch",
                   "hf_rows_consumed", "synth_rows_consumed", "mixup_applied"]
        # Per-batch backbone diagnostic metrics (same names as the
        # post-hoc proxy CSV in 2026-05-05_exp_qhead_improvements so the
        # two can merge cleanly on column name).
        header += ["r2_random", "r2_naive", "u_temporal", "u_batch",
                   "auc", "top1", "top3"]
        # cpc_aux (#344): the CPC InfoNCE auxiliary term's value (blank
        # for runs without --cpc-infonce-weight). Trailing column so
        # name-keyed readers of older CSVs are unaffected.
        header += ["cpc_aux"]
        # SIGReg (#355): per-step term values and the e_t mirror of
        # the dim-usage diagnostic (existing u_temporal/u_batch already
        # read h_t). Blank for runs without --sigreg-embedding /
        # --sigreg-encoding. Trailing so older CSV readers ignore them.
        header += ["sigreg_e", "sigreg_h", "u_temporal_e", "u_batch_e"]
        # (#363) Cross-(batch × time) dim-usage on h_t and e_t. Pools
        # (B, T) into one sample axis — same axis SIGReg pools over for
        # its random-projection statistic, so this is the dim-usage
        # measurement that matches what SIGReg regularises.
        header += ["u_batchtime", "u_batchtime_e"]
        # ema_tau (#388): the live EMA momentum α of the step. Constant for
        # runs without --ema-tau-end, blank for runs without a teacher.
        # Trailing so name-keyed readers of older CSVs are unaffected.
        header += ["ema_tau"]
        # (#409) rep_w: the live weight on L_rep. Constant for runs without
        # --rep-loss-weight-end, blank for a loss_shape that reads no rep
        # weight. l_pred / l_rep / l_align: the UNWEIGHTED value of each
        # term the loss computed this step, blank for a term it skipped.
        # Before #409 the CSV carried the total alone, so a report had to
        # read L_rep as the residual of every other term. l_align is the
        # depth-0 copy, and the `l_align_d*` columns of a
        # --train-rollout-depth run hold every copy. The column is blank
        # under --no-main-contrastive-loss on one patch size, where L_align
        # is added outside the main loss.
        header += ["rep_w", "l_pred", "l_rep", "l_align"]
        # Per-depth forecast error (#373), only on --train-rollout-depth runs.
        if self.rollout_depth:
            header += [f"{self.depth_column_prefix}{j}"
                       for j in self.depth_columns]
        if self.dropped_column:
            header += ["meanstd_dropped"]
        if self.nan_column:
            header += ["nan_dropped", "spike_dropped", "grad_norm"]
        if self.rms_column:
            header += ["patch_rms"]
        if self.sigreg_f_column:
            header += ["sigreg_f"]
        if self.joint_column:
            header += ["l_joint"]
        header += self._term_depth_header(path, len(header))
        if os.path.getsize(path) == 0:
            self._writer.writerow(header)
            self._file.flush()
        else:
            # Resume schema guard (#356-P5): if the existing CSV's header
            # has fewer columns than the writer expects (for example a pre-SIGReg
            # run resumed with --sigreg-embedding/--sigreg-encoding), the
            # appended rows would silently shift column meaning. Refuse
            # rather than corrupt the file. The check compares the first
            # header row's column count against `header` — we don't try
            # to handle a header that is a strict prefix. The safe action
            # is fail-loudly and let the caller pick a fresh CSV.
            try:
                with open(path, "r", newline="") as f:
                    existing_header = next(csv.reader(f), None)
            except StopIteration:
                existing_header = None
            if existing_header is not None and \
                    len(existing_header) != len(header):
                raise SystemExit(
                    f"CSV resume schema mismatch at {path}: existing "
                    f"header has {len(existing_header)} columns, writer "
                    f"expects {len(header)}. Refusing to append (would "
                    f"corrupt the file). Pick a fresh --run-name or "
                    f"move the old CSV aside.")

    def _term_depth_header(self, path, base_length):
        """The term-depth columns this logger writes. A resume keeps the
        header of its CSV: when the CSV does not end with these columns, the
        logger writes none of them. A CSV from before these columns then
        takes the rows of the resume. The column count check still applies.
        """
        if os.path.getsize(path):
            with open(path, newline="") as f:
                existing = next(csv.reader(f), [])
            if existing[base_length:] != self.term_depth_columns:
                self.term_depth_columns = []
        return self.term_depth_columns

    def log(self, step, loss, gap, gap_ratio, ff, fp, tp, cross_batch,
            hf_rows_consumed, synth_rows_consumed, mixup_applied,
            r2_random, r2_naive, u_temporal, u_batch, auc, top1, top3,
            loss_tau_ref=None, cpc_aux=None,
            sigreg_e=None, sigreg_h=None,
            u_temporal_e=None, u_batch_e=None,
            u_batchtime=None, u_batchtime_e=None, ema_tau=None,
            rep_w=None, l_pred=None, l_rep=None, l_align=None,
            cos_err_depths=None, meanstd_dropped=None, nan_dropped=None,
            spike_dropped=None, grad_norm=None, patch_rms=None,
            sigreg_f=None, l_joint=None, terms=None):
        """Buffer one row. ``terms``: the unweighted terms of the step by
        name, which the term-depth columns read. A missing term is blank."""
        if not self._enabled:
            return
        row = [step, loss]
        if self.tau_ref_column:
            # Always write a value when the column is enabled. If the caller
            # hasn't computed it (shouldn't happen with the current trainer)
            # fall back to the unscaled loss to keep schema stable.
            row.append(loss if loss_tau_ref is None else loss_tau_ref)
        row += [gap, gap_ratio, ff, fp, tp, cross_batch,
                hf_rows_consumed, synth_rows_consumed, int(mixup_applied)]
        row += [r2_random, r2_naive, u_temporal, u_batch, auc, top1, top3]
        row.append('' if cpc_aux is None else cpc_aux)
        for extra in (sigreg_e, sigreg_h, u_temporal_e, u_batch_e,
                      u_batchtime, u_batchtime_e, ema_tau,
                      rep_w, l_pred, l_rep, l_align):
            row.append('' if extra is None else extra)
        if self.rollout_depth:
            # Entry j of cos_err_depths is depth j, so a kept column reads
            # its own depth.
            depths = cos_err_depths or []
            row += [depths[j] if j < len(depths) else ''
                    for j in self.depth_columns]
        if self.dropped_column:
            row.append('' if meanstd_dropped is None else meanstd_dropped)
        if self.nan_column:
            row += ['' if v is None else v
                    for v in (nan_dropped, spike_dropped, grad_norm)]
        if self.rms_column:
            row.append('' if patch_rms is None else patch_rms)
        if self.sigreg_f_column:
            row.append('' if sigreg_f is None else sigreg_f)
        if self.joint_column:
            row.append('' if l_joint is None else l_joint)
        row += [(terms or {}).get(name, '')
                for name in self.term_depth_columns]
        self._buffer.append(row)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        if self._enabled and self._buffer:
            self._writer.writerows(self._buffer)
            self._file.flush()
            self._buffer = []

    def close(self):
        if not self._enabled:
            return
        self.flush()
        self._file.close()


class LatentDriftProbe:
    """Fixed-batch h_t drift probe. Rank-0-only CSV writer.

    Holds a fixed ARMA probe batch in device memory. Each ``probe(step)``
    call runs a no-grad, ``eval()``-mode forward through
    ``extract_encoder_latents`` and computes :func:`src.metrics.drift_pair`
    against (a) the previous probe's ``h`` (``kind="adjacent"``) and
    (b) the initial probe's ``h`` (``kind="vs_initial"``). Both rows are
    written per probe step. The initial probe fires on the first
    ``probe`` call and writes no comparison row.

    When the model carries an EMA teacher (#388), every probe also runs the
    teacher path and writes the same two rows for it, tagged ``teacher_h``
    in the ``latent`` column. Both curves then come from one probe batch at
    one cadence, so they are directly comparable.

    CSV columns are ``COLUMNS`` below. A resume starts the probe over: the
    first ``probe`` call of the resumed leg becomes that leg's initial
    snapshot, so its ``vs_initial`` rows reference the resume step, not step
    0. ``step_ref`` records which, and readers must group on it — see
    ``read_drift`` in the #388 experiment's ``make_plots.py``.

    Cached ``h`` tensors are kept on CPU as fp16 so memory stays trivial
    (~10 MB per snapshot at ``B=64, T_lat=256, H=384``). The metric
    itself runs in fp32 on ``device`` after cast-back.
    """

    COLUMNS = ["step", "latent", "kind", "step_ref", "delta_step",
               "drift_cos", "drift_cos_aligned", "rot_gap", "cka"]

    def __init__(self, csv_path, probe_x, device):
        self.csv_path = csv_path
        self.probe_x = probe_x.to(device)
        self.device = device
        self.initial_h = {}
        self.initial_step = None
        self.prev_h = {}
        self.prev_step = None
        self._enabled = is_main_process()
        if not self._enabled:
            self._file = None
            self._writer = None
            return
        new_file = (not os.path.exists(csv_path)
                    or os.path.getsize(csv_path) == 0)
        if not new_file:
            self.assert_csv_schema(csv_path)
        self._file = open(csv_path, "a", newline="")
        self._writer = csv.writer(self._file)
        if new_file:
            self._writer.writerow(self.COLUMNS)
            self._file.flush()

    @classmethod
    def assert_csv_schema(cls, csv_path):
        """Refuse to append rows written under a different schema.

        ``latent`` sits at column 2 (#388), not at the end, so a drift CSV
        written before #388 would swallow 9-field rows under its 8-field
        header without an error and every column after ``step`` would read
        shifted. Runs are in flight against ``COLUMNS``, so the order is
        fixed. On a mismatch the safe action is to stop and let the caller
        move the old CSV aside.
        """
        with open(csv_path, "r", newline="") as fh:
            existing = next(csv.reader(fh), None)
        if existing is not None and existing != cls.COLUMNS:
            raise SystemExit(
                f"CSV resume schema mismatch at {csv_path}: existing header "
                f"{existing} != writer header {cls.COLUMNS}. Refusing to "
                "append (would corrupt the file). Move the old CSV aside or "
                "pick a fresh --run-name.")

    @torch.no_grad()
    def extract_h(self, model):
        """{latent_name: h} on CPU fp16 — the student always, the EMA
        teacher too when the model has one.

        Teacher presence is read off ``ConfigurableModel.ema_embedding`` /
        ``.ema_encoder``. Both are pinned by
        ``tests/test_388_align_teacher_ema_schedule.py`` so a rename cannot
        quietly drop every ``teacher_h`` row.
        """
        was_training = model.training
        model.eval()
        try:
            h, _ = extract_encoder_latents(model, self.probe_x)
            out = {"student_h": h.detach().cpu().to(torch.float16)}
            if getattr(model, "ema_embedding", False) or \
                    getattr(model, "ema_encoder", False):
                t, _ = extract_teacher_encoder_latents(model, self.probe_x)
                out["teacher_h"] = t.detach().cpu().to(torch.float16)
        finally:
            if was_training:
                model.train()
        return out

    def _write(self, step, latent, kind, step_ref, m):
        self._writer.writerow([
            step, latent, kind, step_ref, step - step_ref,
            f"{m['drift_cos'].item():.6f}",
            f"{m['drift_cos_aligned'].item():.6f}",
            f"{m['rot_gap'].item():.6f}",
            f"{m['cka'].item():.6f}",
        ])

    def probe(self, model, step: int):
        if not self._enabled:
            return
        h = self.extract_h(model)
        if not self.initial_h:
            self.initial_h = h
            self.initial_step = step
            self.prev_h = h
            self.prev_step = step
            return
        for latent, snapshot in h.items():
            cur = snapshot.to(self.device).float()
            adj = drift_pair(self.prev_h[latent].to(self.device).float(), cur)
            self._write(step, latent, "adjacent", self.prev_step, adj)
            # vs_initial only when the adjacent-pair isn't already the
            # initial-pair. A second write would be a redundant duplicate row.
            if self.prev_step != self.initial_step:
                ini = drift_pair(
                    self.initial_h[latent].to(self.device).float(), cur)
                self._write(step, latent, "vs_initial", self.initial_step, ini)
        self._file.flush()
        self.prev_h = h
        self.prev_step = step

    def close(self):
        if self._file is not None:
            self._file.close()


class AttnAmplitudeCSV:
    """Sidecar CSV for the attention-amplitude diagnostic.

    One row per (logged step, transformer layer). Columns:
        step, layer_idx, block(enc|fcst),
        qk_logit_maxabs, sa_in_maxabs, sa_out_maxabs,
        resid_post_sa_maxabs, resid_post_ffn_maxabs

    resid_post_sa_maxabs  = residual max-abs right after the SA add.
    resid_post_ffn_maxabs = residual max-abs after the FFN add (end-of-layer
                            value fed to the next layer) — this is where
                            cross-depth residual growth is most visible.

    Append-mode (resume-safe): header only written when the file is empty.
    """

    def __init__(self, path):
        self.path = path
        # Rank-0 only (shared sidecar file). No-op on other ranks.
        self._enabled = is_main_process()
        if not self._enabled:
            self._file = None
            self._writer = None
            return
        self._file = open(path, "a", newline="")
        self._writer = csv.writer(self._file)
        if os.path.getsize(path) == 0:
            self._writer.writerow([
                "step", "layer_idx", "block",
                "qk_logit_maxabs", "sa_in_maxabs", "sa_out_maxabs",
                "resid_post_sa_maxabs", "resid_post_ffn_maxabs"])
            self._file.flush()

    def write_rows(self, step, rows):
        if not self._enabled:
            return
        # rows: (layer_idx, block, qk, sa_in, sa_out, resid_sa, resid_ffn)
        for (layer_idx, block, qk, sa_in, sa_out,
             resid_sa, resid_ffn) in rows:
            self._writer.writerow(
                [step, layer_idx, block, qk, sa_in, sa_out,
                 resid_sa, resid_ffn])
        self._file.flush()

    def close(self):
        if not self._enabled:
            return
        self._file.close()


def cosine_lr(step, lr_start, lr_final, total):
    """The rate of one cosine anneal, clamped at both ends."""
    t = min(max(step, 0), total)
    return lr_final + 0.5 * (lr_start - lr_final) * (
        1.0 + math.cos(math.pi * t / total))


def scheduled_lr(step, lr_start, lr_final, total, warmup=0, shape="cosine",
                 start=0, half_life=0):
    """A linear warmup over `warmup` steps, then one anneal from `lr_start`
    to `lr_final` that ends at step `total` and holds after it. The cosine
    anneal is the shape of the Moirai schedule (uni2ts `get_scheduler`,
    #415). With no warmup it is `cosine_lr` itself. `shape="linear"` makes
    the anneal a straight line (#412ow2). `start` holds the rate at
    `lr_start` until that step, and the anneal runs from it: the stable
    phase, then the decay, of a WSD schedule. `shape="exponential"` halves
    the rate every `half_life` steps from the start of the anneal, down to
    `lr_final` at the lowest (MiniCPM, arXiv 2404.06395, section 6.2).
    `shape="sqrt"` is the 1-sqrt anneal (Hägele and others 2024, arXiv
    2405.18392): `lr_final + (lr_start - lr_final) * (1 - sqrt(t / T))`,
    with `t` the steps since the start of the anneal and `T` its length."""
    if step < warmup:
        return lr_start * step / warmup
    begin = max(warmup, start)
    if step < begin:
        return lr_start
    if shape == "exponential":
        return max(lr_final, lr_start * 0.5 ** ((step - begin) / half_life))
    if shape == "linear":
        t = min(step - begin, total - begin)
        return lr_start + (lr_final - lr_start) * t / (total - begin)
    if shape == "sqrt":
        t = min(step - begin, total - begin)
        return lr_final + (lr_start - lr_final) * (
            1 - math.sqrt(t / (total - begin)))
    return cosine_lr(step - begin, lr_start, lr_final, total - begin)


def check_decay_start(args):
    """Stop a decay start or an exponential anneal that cannot run."""
    exponential = args.lr_decay_shape == "exponential"
    if exponential != (args.lr_half_life > 0):
        sys.exit("ERROR: --lr-decay-shape exponential needs a positive "
                 "--lr-half-life, and --lr-half-life needs that shape.")
    if (args.lr_decay_start or exponential) and args.lr_final is None:
        sys.exit("ERROR: --lr-decay-start and the exponential anneal need "
                 "--lr-final (the floor of the exponential: 0 for none).")
    if args.lr_decay_start and not (
            args.lr_warmup_steps <= args.lr_decay_start
            and (exponential or args.lr_decay_start
                 < (args.lr_cosine_steps or args.total_steps))):
        sys.exit("ERROR: --lr-decay-start must be after the warmup and "
                 "before the end of the anneal (--lr-cosine-steps, else "
                 "--total-steps).")


def check_lr_schedule(args):
    """Stop a warmup that has no anneal to lead into, or that outlasts it,
    and a decay start that cannot run (check_decay_start)."""
    check_decay_start(args)
    if not args.lr_warmup_steps:
        return
    if args.lr_final is None:
        sys.exit("ERROR: --lr-warmup-steps needs --lr-final.")
    if args.lr_warmup_steps >= (args.lr_cosine_steps or args.total_steps):
        sys.exit("ERROR: --lr-warmup-steps must be shorter than the anneal "
                 "(--lr-cosine-steps, else --total-steps).")


def main():
    args = parse_args()

    # The run's own command line, first line of its log. A wrapper builds this
    # command line from a cell name and an environment, so the log is the only
    # place a reader (or a check) can see which flags actually reached the
    # trainer. #401 reads the rollout reduction off this line after the first
    # window of a leg: the objective it selects leaves no other trace — the
    # same file names, the same CSV columns and the same log lines under either
    # word. `shlex.quote` keeps a value with a space readable as one argument.
    print("Command line: " + " ".join(shlex.quote(a) for a in sys.argv),
          flush=True)

    # --train-rollout-distances sets the depth, so it runs before every
    # check that reads --train-rollout-depth.
    resolve_rollout_distances(args)
    if args.train_rollout_distances is not None:
        print(f"Rollout distances {args.train_rollout_distances}: the "
              f"forecaster composes to depth {args.train_rollout_depth}, and "
              f"the copies at depths {kept_rollout_depths(args)} enter the "
              f"loss.", flush=True)
    check_rollout_hill(args)

    # #415: the value-space objective replaces the contrastive one outright.
    # Refuse every flag it does not read here, before the device, the model
    # and the data stream — a run that kept one of them would read as this
    # card's twin and answer another question.
    if args.value_space_objective:
        clash = value_space_conflicts(sys.argv[1:])
        if clash:
            raise SystemExit(
                "--value-space-objective trains on the actual values and "
                "reads no contrastive term, no teacher, no EMA, no CPC "
                "auxiliary and no SIGReg. This command "
                "line still names " + ", ".join(clash) + ". Drop them "
                "(#415).")
        if args.forecaster_kind != "transformer":
            raise SystemExit(
                "--value-space-objective needs the single-step transformer "
                f"forecaster; got --forecaster-kind {args.forecaster_kind}.")
    # Before the patch sizes, so a joint run names its own clashes first.
    check_joint_teacher(args)
    multi_patch_sizes = parse_multi_patch_sizes(args)

    check_crossfade_parents(args)
    check_gift_pretrain(args)
    check_mean_std(args)
    check_skip_nan(args)
    check_patch_rms(args)
    check_start_window_targets(args)
    check_contrastive_rows(args)
    check_patch_stats(args)
    # #412: the Moirai parts reach the contrastive objective by row. The
    # value-space objective reads rows on its own already. Both are row
    # objectives: one input step (the split, the sizes, the filter) feeds
    # them, and the row search of --skip-nan-samples calls them again.
    rows_contrastive = moirai_contrastive(args)
    row_objective = args.value_space_objective or rows_contrastive

    # Distributed (opt-in, env-driven): launch with
    #   torchrun --nproc_per_node=N experiments/.../train.py ...
    # WORLD_SIZE<=1 (the default, no torchrun) → (0,1,0,False) and every
    # dist_utils helper is a strict no-op, so the single-GPU path is
    # byte-identical. --batch-size is PER RANK. The loss sees the global
    # W*B batch via gather_latents (2-GPU @ B/2 == 1-GPU @ B).
    rank, world_size, local_rank, distributed = setup_distributed()
    if distributed:
        args.device = f"cuda:{local_rank}"

    device = torch.device(args.device)
    # Identical model init on every rank (also broadcast post-build). Data
    # RNG is offset per rank below so each rank streams DIFFERENT samples.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    import numpy as _np
    _np.random.seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    if args.resume:
        args.run_name = safe_run_name(args.save_dir, args.run_name)

    # -- Model -----------------------------------------------------------------
    model_config = dict(MODEL_CONFIG)
    model_config["C"] = args.n_channels
    model_config["H"] = args.d_model
    model_config["nhead"] = args.n_heads
    model_config["num_layers"] = args.num_layers
    model_config["encoder_type"] = args.encoder_type
    model_config["enc_transformer_num_layers"] = args.enc_num_layers
    model_config["enc_transformer_nhead"] = args.enc_nhead
    model_config["enc_transformer_ffn_mult"] = args.enc_ffn_mult
    model_config["enc_transformer_dropout"] = args.enc_dropout
    model_config["enc_transformer_depthwise_conv"] = args.enc_depthwise_conv
    model_config["enc_transformer_chunk_size"] = args.enc_chunk_size
    model_config["enc_transformer_use_grad_checkpoint"] = not args.enc_no_grad_ckpt
    model_config["freq_emb_dim"] = args.freq_emb_dim
    model_config["seasonality_emb_dim"] = args.seasonality_emb_dim
    model_config["rev_norm_kind"] = args.rev_norm_kind
    # #419: the vocabulary gives the rows of the frequency table (v1: 10,
    # the default), and zero left padding needs a normaliser that skips it.
    model_config["num_freqs"] = len(FREQ_VOCABS[args.freq_vocab])
    model_config["rev_norm_skip_leading_zeros"] = args.gift_pretrain
    if args.rev_norm_kind == "ewma":
        model_config["rev_norm_span"] = args.rev_norm_span
    model_config["patch_stats_kind"] = args.patch_stats
    # CLIP-style learnable τ (#28). When --learnable-tau is set, the model
    # registers `log_inv_tau` as an nn.Parameter (init from args.tau or 0.07).
    # The trainer passes `model.tau()` (a 0-d tensor) as `tau_override` to
    # the loss so gradient flows. After each optimizer.step we clamp.
    tau_init = args.tau if args.tau is not None else 0.07
    model_config["learnable_tau"] = bool(args.learnable_tau)
    model_config["tau_init"] = tau_init
    model_config["num_encoder_layers"] = args.num_encoder_layers
    model_config["encoder_dropkey"] = args.encoder_dropkey
    model_config["encoder_dropkey_share_heads"] = args.encoder_dropkey_share_heads
    model_config["encoder_dropkey_share_layers"] = args.encoder_dropkey_share_layers
    model_config["residual_dtype"] = args.residual_dtype
    model_config["attn_dtype"] = args.attn_dtype
    model_config["ffn_dtype"] = args.ffn_dtype
    model_config["conv_dtype"] = args.conv_dtype
    model_config["patch_emb_dtype"] = args.patch_emb_dtype
    # Depthwise-conv placement (mutually exclusive integer kernel sizes).
    # --depthwise-conv N (default 3) → NEW (Conformer-style) placement.
    # --deprecated-depthwise-conv N (default 0) → LEGACY in-place on residual,
    #   for resuming pre-refactor checkpoints. Both 0 = no conv.
    if args.depthwise_conv > 0 and args.deprecated_depthwise_conv > 0:
        raise ValueError(
            "--depthwise-conv and --deprecated-depthwise-conv are mutually "
            "exclusive (got --depthwise-conv {}, --deprecated-depthwise-conv {})"
            .format(args.depthwise_conv, args.deprecated_depthwise_conv))
    model_config["depthwise_conv"] = args.depthwise_conv
    model_config["deprecated_depthwise_conv"] = args.deprecated_depthwise_conv
    if not 0.0 <= args.dropout < 1.0:
        raise SystemExit(f"--dropout must be in [0, 1); got {args.dropout!r}.")
    model_config["dropout"] = args.dropout
    # Forecaster bottleneck (#286 follow-up, v13). When None on both the
    # ConfigurableModel side defaults them to (H, nhead) — full no-op for
    # all pre-v13 runs / checkpoints. v13: 128 + 4 (vs encoder H=384 / 6).
    model_config["forecaster_d_model"] = args.forecaster_d_model
    model_config["forecaster_n_heads"] = args.forecaster_n_heads
    # CPC multi-step linear forecaster (#316). Defaults ("transformer", 12)
    # are a no-op for every legacy run/checkpoint.
    model_config["forecaster_kind"] = args.forecaster_kind
    model_config["cpc_k_steps"] = args.cpc_k_steps
    # CPC InfoNCE auxiliary (#344): create the learnable W_1 only when the
    # term is enabled (weight > 0), so disabled runs keep an unchanged
    # state_dict / param count.
    if args.cpc_infonce_weight > 0 and args.forecaster_kind in ("cpc", "linear_cpc"):
        raise SystemExit(
            "--cpc-infonce-weight is the single-step CPC InfoNCE auxiliary (#344) "
            "and operates on a 4-D forecaster latent; it is not defined for the "
            f"cpc_multistep forecaster (--forecaster-kind {args.forecaster_kind}). "
            "Use --forecaster-kind transformer, or drop --cpc-infonce-weight.")
    if args.no_main_contrastive_loss and not (
            args.cpc_infonce_weight > 0 or args.align_loss_weight > 0
            or args.sigreg_embedding or args.sigreg_encoding
            or args.sigreg_forecast):
        raise SystemExit(
            "--no-main-contrastive-loss drops the only contrastive term, so the "
            "objective would be empty; pass --cpc-infonce-weight and/or "
            "--align-loss-weight > 0 and/or --sigreg-embedding / "
            "--sigreg-encoding.")
    model_config["cpc_infonce"] = args.cpc_infonce_weight > 0
    # #415: the value head, the one module the value-space objective adds.
    # 0 on every other run, so the model is the cell's unchanged.
    model_config["value_head_quantiles"] = (
        len(QUANTILE_LEVELS) if args.value_space_objective else 0)
    # #417: one patch encoder and one value head per size. Empty on every
    # other run, so the model is the one above, unchanged.
    model_config["multi_patch_sizes"] = multi_patch_sizes
    # #421: the bound of the GRU input. 0 on every other run.
    model_config["gru_input_bound"] = args.gru_input_bound
    model_config["qk_norm"] = bool(args.qk_norm)
    model_config["attn_out_norm"] = bool(args.attn_out_norm)
    model_config["log_attn_amplitude"] = bool(args.log_attn_amplitude)
    # EMA-target teacher (#353). Two independent flags so the embedding-only
    # and encoder-only ablations are reachable. Arm 1 of the issue sets both.
    # Combination with --stopgrad-positive-h is rejected here (the teacher
    # IS the target stop-grad — passing both is intent-conflicting).
    if (args.ema_embedding or args.ema_encoder) and args.stopgrad_positive_h:
        raise SystemExit(
            "--ema-embedding/--ema-encoder are mutually exclusive with "
            "--stopgrad-positive-h: the teacher path replaces the stop-grad. "
            "Drop one.")
    _EMA_LOSS_SHAPES = (
        "cosine_similarity_batch_full_hh_negs_xshh_allt",
        "cosine_similarity_batch_split_pred_rep",
        "cosine_similarity_batch_rep_only",
        JOINT_TEACHER_SHAPE,
    )
    # The shape restriction is about the teacher's h_{t+1} REPLACING the
    # student's positive inside contrastive_latent_loss. Under
    # --no-main-contrastive-loss that call never happens, so the teacher only
    # feeds the auxiliary terms (--align-target teacher, #388) and any shape
    # is fine.
    if (args.ema_embedding or args.ema_encoder) and \
            not args.no_main_contrastive_loss and \
            args.loss_shape not in _EMA_LOSS_SHAPES:
        raise SystemExit(
            "--ema-embedding/--ema-encoder only implemented for "
            f"--loss-shape in {_EMA_LOSS_SHAPES}.")
    if (args.ema_embedding or args.ema_encoder) and not (0.0 <= args.ema_tau < 1.0):
        raise SystemExit("--ema-tau must be in [0, 1); got "
                         f"{args.ema_tau!r}.")
    # Parse --extra-save-steps at validation time (not deep in the training
    # loop) so a malformed value fails immediately instead of after model +
    # dataloader construction — the parser raises SystemExit on bad input.
    _extra_save_steps = parse_extra_save_steps(args.extra_save_steps)
    # α = 1.0 is a legal END value (a teacher frozen at the end of the
    # budget). It is not a legal start value, since a teacher that never
    # moves at all is a plain frozen init.
    if args.ema_tau_end is not None and not (0.0 < args.ema_tau_end <= 1.0):
        raise SystemExit("--ema-tau-end must be in (0, 1]; got "
                         f"{args.ema_tau_end!r}.")
    if args.ema_tau_end is not None and not (args.ema_embedding
                                             or args.ema_encoder):
        raise SystemExit("--ema-tau-end schedules the EMA teacher's momentum "
                         "but no teacher exists; pass --ema-embedding "
                         "and/or --ema-encoder.")
    # #393: the anchor only means something for a schedule that ramps.
    if args.ema_tau_ramp_steps is not None:
        if args.ema_tau_ramp_steps <= 0:
            raise SystemExit("--ema-tau-ramp-steps must be positive; got "
                             f"{args.ema_tau_ramp_steps!r}.")
        if args.ema_tau_end is None:
            raise SystemExit("--ema-tau-ramp-steps anchors the α ramp but no "
                             "ramp is configured; pass --ema-tau-end.")
    # The cosine and log shapes bend the α ramp, so the ramp must have an
    # end value.
    if args.ema_tau_shape in ("cosine", "log") and args.ema_tau_end is None:
        raise SystemExit(f"--ema-tau-shape {args.ema_tau_shape} bends the α "
                         "ramp but no ramp is configured; pass --ema-tau-end.")
    # #409: the L_rep weight schedule. Every refusal below stops a run whose
    # command line states a decay the objective would not carry.
    if args.rep_loss_weight_end is not None:
        if args.rep_loss_weight_end < 0.0:
            raise SystemExit("--rep-loss-weight-end must be ≥ 0; got "
                             f"{args.rep_loss_weight_end!r}.")
        if args.loss_shape not in REP_WEIGHT_SHAPES:
            raise SystemExit(
                "--rep-loss-weight-end decays the weight on L_rep, and "
                f"loss_shape {args.loss_shape!r} reads no rep weight. The "
                f"shapes that do are {REP_WEIGHT_SHAPES}.")
        if args.no_main_contrastive_loss:
            raise SystemExit(
                "--rep-loss-weight-end decays a term of the main "
                "contrastive loss, and --no-main-contrastive-loss drops "
                "that loss whole. The decay would move nothing.")
        if args.rep_loss_weight_end == 0.0 and not keeps_gradient_without_rep(args):
            raise SystemExit(
                "--rep-loss-weight-end 0.0 removes L_rep, and this run keeps "
                "no other term that carries a gradient. The backward pass "
                "would have nothing to differentiate at the end of the ramp. "
                "Add --align-loss-weight, --cpc-infonce-weight, "
                "--align-moco-loss-weight or a SIGReg term with a weight "
                "above 0, or decay to a value above 0.")
    if args.rep_loss_weight_ramp_steps is not None:
        if args.rep_loss_weight_ramp_steps <= 0:
            raise SystemExit("--rep-loss-weight-ramp-steps must be positive; "
                             f"got {args.rep_loss_weight_ramp_steps!r}.")
        if args.rep_loss_weight_end is None:
            raise SystemExit(
                "--rep-loss-weight-ramp-steps anchors the L_rep weight ramp "
                "but no ramp is configured; pass --rep-loss-weight-end.")
    # #388: L_align's teacher target. Both preconditions are hard errors —
    # silently falling back to the student target is the #382 bug this flag
    # exists to fix. The target applies to both L_align paths (#390): the
    # standalone align_loss() under --no-main-contrastive-loss, and the
    # --align-loss-weight add-on inside contrastive_latent_loss.
    if args.align_target == "teacher":
        if not (args.ema_embedding or args.ema_encoder):
            raise SystemExit(
                "--align-target teacher needs an EMA teacher; pass "
                "--ema-embedding and/or --ema-encoder.")
        if args.align_loss_weight <= 0:
            raise SystemExit(
                "--align-target teacher picks the target of L_align, but "
                "this run has no L_align term; pass --align-loss-weight.")
    if args.align_loss_kind != "cosine" and args.align_loss_weight <= 0:
        raise SystemExit(
            f"--align-loss-kind {args.align_loss_kind} picks the form of "
            "L_align, but this run has no L_align term; pass "
            "--align-loss-weight.")
    # The trainer pools each rollout depth over the ranks with one all-gather
    # (#373). The raw depths of l2_raw have no gather of their own.
    if (args.align_loss_kind == "l2_raw" and args.train_rollout_depth > 0
            and int(os.environ.get("WORLD_SIZE", "1")) > 1):
        raise SystemExit("--align-loss-kind l2_raw with --train-rollout-depth "
                         "does not pool its raw depths over the ranks. Run "
                         "it on one rank.")
    model_config["ema_embedding"] = bool(args.ema_embedding)
    model_config["ema_encoder"] = bool(args.ema_encoder)
    model_config["latent_sphere"] = bool(args.latent_sphere)
    if args.latent_sphere and args.forecaster_kind != "transformer":
        raise SystemExit("--latent-sphere needs --forecaster-kind transformer.")
    # LeJEPA SIGReg (#355): the term contributes nothing to the model's
    # state_dict (no buffers. M projections resampled per forward), so
    # there is no model_config to thread through — only the run-level
    # knobs are read from args at the loss-call site below. Reject
    # nonsense combinations here.
    if args.sigreg_embedding_weight < 0:
        raise SystemExit(
            f"--sigreg-embedding-weight must be ≥ 0; got "
            f"{args.sigreg_embedding_weight}.")
    if args.sigreg_encoding_weight < 0:
        raise SystemExit(
            f"--sigreg-encoding-weight must be ≥ 0; got "
            f"{args.sigreg_encoding_weight}.")
    if args.sigreg_forecast_weight < 0:
        raise SystemExit(
            f"--sigreg-forecast-weight must be ≥ 0; got "
            f"{args.sigreg_forecast_weight}.")
    if args.sigreg_m <= 0:
        raise SystemExit(f"--sigreg-m must be > 0; got {args.sigreg_m}.")
    if args.sigreg_t_knots < 3:
        raise SystemExit("--sigreg-t-knots must be ≥ 3 (trapezoidal rule "
                         f"needs at least 3 knots); got {args.sigreg_t_knots}.")
    if args.train_rollout_depth < 0:
        raise SystemExit("--train-rollout-depth must be ≥ 0; got "
                         f"{args.train_rollout_depth}.")
    if args.train_rollout_depth > 0 and args.forecaster_kind != "transformer":
        # The depth applies the forecaster to its OWN output, so it needs one
        # operator whose output lives in its own input space. Only
        # --forecaster-kind transformer is that. The guard rejects every
        # other kind rather than only today's two, so a kind added later
        # cannot pick up the flag by default. The CPC families are named
        # because they are the ones that exist and the reason they cannot
        # compose is instructive.
        why = (" (K parallel heads, f^(k)_t = W_k h_t, each predicting its "
               "own horizon straight from h_t)"
               if args.forecaster_kind in ("cpc", "linear_cpc") else "")
        raise SystemExit(
            "--train-rollout-depth applies the forecaster to its own output, "
            "so it needs the single transformer forecaster. "
            f"--forecaster-kind {args.forecaster_kind}{why} composes no such "
            "operator. Use --forecaster-kind transformer, or drop "
            "--train-rollout-depth (#373).")
    if args.train_rollout_depth > 0 and rollout_depth_has_no_consumer(args):
        # No term of this run ties f to h, so every depth copy adds exactly
        # zero: the run trains at k = 0 and the CSV still writes k + 1
        # plausible cos_err_dj curves, because the diagnostic reads the depth
        # tensors and not the loss. Refuse it here rather than let the
        # diagnostic pass for the objective.
        raise SystemExit(
            f"--train-rollout-depth {args.train_rollout_depth} has no term to "
            "enter: the depths ride on the terms that tie f to h, and this "
            f"run keeps none of them. {main_term_depth_gap(args)}; "
            "--align-loss-weight and --cpc-infonce-weight are both 0; SIGReg, "
            "L_rep and align_moco carry no f. Add --align-loss-weight or "
            "--cpc-infonce-weight, change the main term, or drop "
            "--train-rollout-depth (#373).")
    configure_loss_spec(args)
    mup_without_base = [f for f, on in (
        ("--mup-base-n-heads", args.mup_base_n_heads is not None),
        ("--mup-init-input", args.mup_init_input != 1.0),
        ("--mup-init-hidden", args.mup_init_hidden != 1.0),
        ("--mup-init-output", args.mup_init_output != 1.0),
        ("--mup-attn-mult", args.mup_attn_mult != 1.0),
        ("--mup-base-num-layers", args.mup_base_num_layers is not None),
        ("--mup-base-num-encoder-layers", args.mup_base_num_encoder_layers is not None),
        ("--mup-depth-alpha", args.mup_depth_alpha != 1.0)) if on]
    if mup_without_base and not args.mup_base_d_model:
        raise SystemExit(f"{', '.join(mup_without_base)} needs --mup-base-d-model "
                         "(muP, docs/mup.md).")
    if not 0.5 <= args.mup_depth_alpha <= 1.0:
        raise SystemExit(f"--mup-depth-alpha must be in [0.5, 1], not {args.mup_depth_alpha}.")
    if args.zero_time_scale_embedding and not (args.freq_emb_dim > 0
                                               or args.seasonality_emb_dim > 0):
        raise SystemExit("--zero-time-scale-embedding needs a time-scale "
                         "embedding: --freq-emb-dim or --seasonality-emb-dim "
                         "above 0.")
    model = ConfigurableModel(**model_config).to(device)
    if args.latent_sphere:
        print(f"Latent sphere: e, h and f at radius sqrt({args.d_model}) = "
              f"{math.sqrt(args.d_model):g}; SIGReg reads e and h before it")
    if args.sigreg_latent_scale != 1.0:
        print(f"SIGReg latent scale: {args.sigreg_latent_scale} "
              f"({sigreg_scale(args, args.d_model):g} at d_model {args.d_model})")
    optimizer = optim.AdamW(
        mup_setup(model, model_config, args) if args.mup_base_d_model
        else model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
    )
    if args.zero_time_scale_embedding:
        # After the init (muP included): the tables stay at 0 (#482).
        n = zero_time_scale_embedding_(model)
        print(f"Time-scale embedding: {n} table(s) at 0, frozen (#482)")

    start_step = 0
    best_gap, best_gap_step = -float("inf"), 0
    best_loss, best_loss_step = float("inf"), 0
    ema_loss, ema_gap = None, None
    restored = {}

    if args.resume:
        model.load_state_dict(resume_state(model, args))
        restored = load_training_state(optimizer, args.resume, device=device)
        start_step = restored["step"]
        # The schedule the checkpoint trained under (#414). A resume that
        # omits the flags keeps the same curve, and a resume that names a
        # different one says so and follows the command line.
        saved_sched = restored.get("lr_schedule")
        if saved_sched:
            if args.lr_final is None:
                args.lr = saved_sched["lr_start"]
                args.lr_final = saved_sched["lr_final"]
                args.lr_cosine_steps = saved_sched["cosine_steps"]
                args.lr_warmup_steps = saved_sched.get("warmup_steps", 0)
                args.lr_decay_shape = saved_sched.get("decay_shape", "cosine")
                args.lr_decay_start = saved_sched.get("decay_start", 0)
                args.lr_half_life = saved_sched.get("half_life", 0)
                print(f"  [lr] resumed schedule from the checkpoint: "
                      f"{args.lr:g} to {args.lr_final:g} over "
                      f"{args.lr_cosine_steps} steps, warmup "
                      f"{args.lr_warmup_steps}, shape "
                      f"{args.lr_decay_shape}, decay start "
                      f"{args.lr_decay_start}, half-life "
                      f"{args.lr_half_life}")
            else:
                live = (args.lr, args.lr_final,
                        args.lr_cosine_steps or args.total_steps,
                        args.lr_warmup_steps, args.lr_decay_shape,
                        args.lr_decay_start, args.lr_half_life)
                held = (saved_sched["lr_start"], saved_sched["lr_final"],
                        saved_sched["cosine_steps"],
                        saved_sched.get("warmup_steps", 0),
                        saved_sched.get("decay_shape", "cosine"),
                        saved_sched.get("decay_start", 0),
                        saved_sched.get("half_life", 0))
                if live != held:
                    print(f"  [lr] WARNING: the checkpoint holds {held} and "
                          f"the command line names {live}. The command line "
                          f"wins.")
        best_gap = restored["best_val_ff"]
        best_gap_step = restored["best_step"]
        best_loss = restored.get("best_loss", float("inf"))
        best_loss_step = restored.get("best_loss_step", 0)
        ema_loss = restored.get("ema_loss", None)
        ema_gap = restored.get("ema_gap", None)
        try:
            if restored.get("rng_state_torch") is not None:
                # load_training_state calls torch.load(..., map_location=device)
                # with device=cuda, which moves the saved CPU ByteTensor onto
                # the GPU. torch.set_rng_state requires a CPU ByteTensor, so
                # we must explicitly .cpu() it back before casting / restoring.
                # Reference: May 3 2026 #10-resume incident — silent failure
                # ("RNG state must be a torch.ByteTensor") caused the resumed
                # run's per-batch loss std to jump +52% at step 30k because
                # torch RNG was effectively re-seeded from clock.
                rng = restored["rng_state_torch"].cpu()
                if rng.dtype != torch.uint8:
                    rng = rng.byte()
                torch.set_rng_state(rng)
            if restored.get("rng_state_numpy") is not None:
                _np.random.set_state(restored["rng_state_numpy"])
        except Exception as e:
            print(f"  [checkpoint] WARNING: Could not restore RNG state: {e}")
        print(f"Resumed from {args.resume} at step {start_step}")

    # Every rank must start from byte-identical weights/buffers (fresh
    # init or resumed). No-op when not distributed.
    broadcast_module(model)

    _loss_mode = ""  # only used in the distributed arm of the print below.
    # hoisted so a future edit can't turn the lazy reference into an
    # UnboundLocalError on the single-GPU path.
    if distributed:
        _loss_mode = ("SHARDED loss (local negatives only, B/world_size — "
                      "NOT single-GPU-equivalent)" if args.shard_loss_on_batch
                      else "gathered loss (global negatives, == 1-GPU @ global B)")
    print(f"Device: {device} | Params: {count_parameters(model):,}"
          + (f" | DDP rank {rank}/{world_size} (per-rank bs={args.batch_size}, "
             f"global bs={args.batch_size * world_size}) | {_loss_mode}"
             if distributed else ""))
    if args.value_space_objective:
        print(f"Objective: value-space objective (#415) — pinball on the "
              f"actual values, {len(QUANTILE_LEVELS)} quantiles, rollout "
              f"depth {args.train_rollout_depth} in value space, "
              f"reduce={args.train_rollout_reduce}. No teacher, no EMA, no "
              f"L_rep, no L_align, no CPC, no SIGReg.")
    if rows_contrastive:
        print("Objective (#412): the contrastive objective by row. Each row "
              "reads its own patch size. L_rep, its MoCo keys and SIGReg "
              "read every row of the step, on the time grid of the finest "
              "size, where a latent of size P repeats P/G times; L_align "
              "pulls each patch toward the next patch of its own row. A "
              "dropped row reads zeros and counts as padding, so it leaves "
              "every term."
              + (" L_pred pairs each patch with the next patch of its own "
                 "row, rollout depths included, and each pair fills P/G "
                 "positions of the same grid, so its negatives read every "
                 "row." if args.loss_shape == SPLIT_SHAPE
                 and not args.no_main_contrastive_loss else ""))
    if multi_patch_sizes:
        heads = (" and one value head" if args.value_space_objective
                 else " (and its EMA teacher copy)"
                 if args.ema_embedding else "")
        print(f"Multi-patch (#417): one patch encoder{heads} per "
              f"patch size {multi_patch_sizes}. Each sample draws its size "
              f"from its frequency's range; a sample with no frequency label "
              f"draws from every size.")
    if args.rev_norm_kind == "meanstd":
        counted = ("the loss counts only the patches after it"
                   if args.value_space_objective
                   else "the contrastive terms keep every real position")
        if args.meanstd_no_leak:
            print("Scaling (#482): instance normalisation with no target "
                  "leak. Each window draws a context of 1 patch to half of "
                  "its whole patches of real values. loc and scale come from "
                  "the context, and each term keeps only the anchors whose "
                  "next patch starts after it. No term reads a window with "
                  "no target after its context.")
        else:
            print(f"Scaling (#421): the mean/std scaling of Moirai 1.0. Each "
                  f"window draws a target fraction r ~ U[0.15, 0.5] of its whole "
                  f"patches of real values. loc and scale come from the observed "
                  f"values before the split, and {counted}. A size needs two "
                  f"whole patches of real values (uni2ts GetPatchSize).")
        if args.meanstd_z_max > 0:
            print(f"Window filter (#421, Moirai 2.0): a window whose target "
                  f"part holds a |z| above {args.meanstd_z_max:g} leaves the "
                  f"batch. The losses CSV logs the dropped share of each step "
                  f"(meanstd_dropped).")
    print(f"Training for {args.total_steps} steps, bs={args.batch_size}, "
          f"lr={args.lr}, T={args.t_raw}, C={args.n_channels}, "
          f"mix_ratio={args.mix_ratio}, "
          f"freq_emb_dim={args.freq_emb_dim}, "
          f"seasonality_emb_dim={args.seasonality_emb_dim}, "
          f"mixup_p={args.mixup_p}, "
          f"rev_norm_kind={args.rev_norm_kind}"
          + (f"(span={args.rev_norm_span})" if args.rev_norm_kind == 'ewma' else "")
          + f", patch_stats={args.patch_stats}"
          + f", encoder_type={args.encoder_type}")
    print(f"Checkpoints: {args.save_dir}/{args.run_name}_*.pth")

    csv_path = os.path.join(args.save_dir, f"{args.run_name}_losses.csv")
    csv_logger = CSVLogger(
        csv_path, flush_every=100,
        rollout_depth=args.train_rollout_depth,
        depth_columns=kept_rollout_depths(args),
        # #415 keeps no contrastive term, so the tau-reference curve has no
        # shape to be taken at and the per-depth columns hold a value error.
        tau_ref_column=not args.value_space_objective,
        depth_column_prefix=("val_err_d" if args.value_space_objective
                             else "cos_err_d"),
        dropped_column=(args.rev_norm_kind == "meanstd"
                        and args.meanstd_z_max > 0),
        nan_column=args.skip_nan_samples,
        rms_column=args.patch_rms_weight > 0,
        sigreg_f_column=args.sigreg_forecast,
        joint_column=args.loss_shape == JOINT_TEACHER_SHAPE,
        term_depth_columns=term_depth_columns(args))
    print(f"Loss CSV: {csv_path}")

    # Latent-drift probe (rank-0 only). Fixed ARMA batch drawn once and
    # kept for the whole run. Cadence defaults to --save-every.
    latent_drift_probe = None
    if args.latent_drift_probe:
        drift_every = (args.latent_drift_probe_every
                       if args.latent_drift_probe_every > 0
                       else args.save_every)
        drift_csv_path = os.path.join(
            args.save_dir, f"{args.run_name}_latent_drift.csv")
        probe_x = generate_random_batch(
            batch_size=args.latent_drift_probe_batch_size,
            T_raw=args.t_raw, C=args.n_channels,
            seed=args.latent_drift_probe_seed, dimension=4)
        latent_drift_probe = LatentDriftProbe(
            drift_csv_path, probe_x, device)
        print(f"Latent-drift CSV: {drift_csv_path} "
              f"(every {drift_every} steps, "
              f"probe_bs={args.latent_drift_probe_batch_size}, "
              f"probe_seed={args.latent_drift_probe_seed})")
        # Initial probe at start_step so the first adjacent-pair row
        # covers step_ref=start_step.
        latent_drift_probe.probe(model, start_step)
    else:
        drift_every = 0

    # Sidecar attention-amplitude diagnostic CSV (opt-in). Only created when
    # --log-attn-amplitude is set. Otherwise None and the per-step hook is a
    # strict no-op (the global ATTN_AMP_DIAG.active stays False forever).
    attn_amp_csv = None
    if args.log_attn_amplitude:
        attn_amp_path = os.path.join(
            args.save_dir, f"{args.run_name}_attn_amplitude.csv")
        attn_amp_csv = AttnAmplitudeCSV(attn_amp_path)
        print(f"Attn-amplitude CSV: {attn_amp_path} "
              f"(every {args.log_attn_amplitude_every} steps)")

    # -- Data -----------------------------------------------------------------
    C = args.n_channels
    all_parents = args.crossfade_parents == "all"
    if (not all_parents and args.synth_kind != "forked-arma"
            and (args.crossfade_ratio > 0 or args.crossfade_triplets > 0)):
        raise ValueError(
            "--crossfade-ratio / --crossfade-triplets require --synth-kind forked-arma")
    # --batch-size counts every row of a step, the triplet rows too (#425): the
    # loader samples rows["sampled"] rows and appends the triplets.
    # Crossfade rows are blended FROM the real rows (they consume no extra HF
    # rows), so they shrink hf_bs but not hf_rows_per_step's per-real accounting.
    rows = step_rows(args.batch_size, args.mix_ratio, args.crossfade_ratio,
                     args.crossfade_triplets, args.crossfade_triplets_on_top)
    synth_bs, cross_bs, hf_bs = rows["synth"], rows["cross"], rows["real"]
    hf_rows_per_step = hf_bs * C
    synth_rows_per_step = synth_bs * C
    if args.resume and restored.get("hf_rows_consumed", 0) > 0:
        hf_rows_consumed = restored["hf_rows_consumed"]
        synth_rows_consumed = restored.get("synth_rows_consumed", 0)
    else:
        hf_rows_consumed = start_step * hf_rows_per_step
        synth_rows_consumed = start_step * synth_rows_per_step
    synth_seed = args.synth_seed if args.synth_seed is not None else args.seed + 10_000
    # Per-rank data offset: each rank MUST stream different samples, else
    # the gathered global batch is just W identical shards and the larger
    # negative pool is fake. Distinct synth seed + HF skip stride per rank
    # (rank 0 offset = 0, so the restored rank-0 counter stays the base).
    if distributed:
        synth_seed += rank * 1_000_003
        hf_rows_consumed += rank * max(1, hf_rows_per_step) * 100_003

    if all_parents:
        # #489: as the stream, a resumed leg draws new rows from its position.
        # The other paths draw again from their first rows.
        synth_seed = [synth_seed, hf_rows_consumed]

    real_rows = (gift_rows(args, C, hf_rows_consumed)
                 if args.gift_pretrain else None)
    if args.synth_kind == "composite":
        synth_kwargs = {}
        if args.enable_pulse:
            synth_kwargs["enable_pulse"] = True
        if args.seas_heavy:
            synth_kwargs["n_free_waves"] = 1
            synth_kwargs["n_seas_tied_waves"] = 2
        if args.more_primitives:
            synth_kwargs["enable_more_primitives"] = True
        if args.env_gain_max != 10.0:
            synth_kwargs["env_gain_range"] = (1.0 / args.env_gain_max,
                                               args.env_gain_max)
        data_loader = create_mixed_composite_dataloader(
            repo_id=args.hf_repo, batch_size=rows["sampled"], C=C,
            mix_ratio=args.mix_ratio,
            path_in_repo=args.hf_path, split=args.split,
            skip_rows=hf_rows_consumed, T_raw=args.t_raw, seed=synth_seed,
            emit_freq_ids=(args.freq_emb_dim > 0 or args.seasonality_emb_dim > 0),
            synth_kwargs=synth_kwargs or None, real_rows=real_rows,
            crossfade_ratio=args.crossfade_ratio,
            zero_padding=args.gift_pretrain,
        )
    elif args.synth_kind == "forked-arma":
        data_loader = create_mixed_forked_arma_dataloader(
            repo_id=args.hf_repo, batch_size=rows["sampled"], C=C,
            mix_ratio=args.mix_ratio, crossfade_ratio=args.crossfade_ratio,
            cross_triplets=args.crossfade_triplets,
            path_in_repo=args.hf_path, split=args.split,
            skip_rows=hf_rows_consumed, T_raw=args.t_raw, seed=synth_seed,
            emit_freq_ids=(args.freq_emb_dim > 0 or args.seasonality_emb_dim > 0),
            real_rows=real_rows,
            # #421: the stream pads with zeros, and the crossfade keeps them.
            zero_padding=args.gift_pretrain,
        )
    else:
        data_loader = create_mixed_periodic_dataloader(
            repo_id=args.hf_repo, batch_size=rows["sampled"], C=C,
            mix_ratio=args.mix_ratio,
            path_in_repo=args.hf_path, split=args.split,
            skip_rows=hf_rows_consumed, T_raw=args.t_raw, seed=synth_seed,
            emit_freq_ids=(args.freq_emb_dim > 0 or args.seasonality_emb_dim > 0),
            real_rows=real_rows,
        )
    real_frac = (1 - args.mix_ratio - args.crossfade_ratio) * 100
    trip_rows = rows["triplet"]
    print(f"Data: MIX {real_frac:.0f}% HF + {args.mix_ratio*100:.0f}% synth "
          f"({args.synth_kind}) + {args.crossfade_ratio*100:.0f}% crossfade "
          f"+ {args.crossfade_triplets} triplet(s)={trip_rows} rows, "
          f"hf_bs={hf_bs}, synth_bs={synth_bs}, cross_bs={cross_bs}, "
          f"total_bs={rows['total']}")
    if args.gift_pretrain:
        print(f"Data: the real rows are Salesforce/GiftEvalPretrain (#419), "
              f"uni2ts sampling, 1,024-value windows, left zero padding, "
              f"frequency vocabulary {args.freq_vocab}, stream seed "
              f"[{args.seed}, {hf_rows_consumed}]")
    if all_parents:
        print(f"Data: each crossfade row blends 2 rows of the real rows and "
              f"the composite rows (#489), synthetic seed {synth_seed}")
    data_iter = iter(data_loader)
    sys.stdout.flush()

    # CF_NAN_DEBUG=1 (#421): the NaN diagnostic mode, src/nan_debug.py. None,
    # and so inert, when the variable is unset.
    nan_debug = NanDebug.from_env(
        model, optimizer,
        os.path.join(args.save_dir, f"{args.run_name}_nan_dump.pt"))
    if nan_debug is not None:
        print(f"NaN debug (CF_NAN_DEBUG=1): each step checks its loss, its "
              f"gradients and its weights. The first non-finite value "
              f"writes {nan_debug.dump_path} and stops the run with exit "
              f"code {NAN_DEBUG_EXIT}.")
    if args.skip_nan_samples:
        print("Skip NaN samples (#421): a step with a non-finite loss or "
              "gradient drops only the rows that cause it, found by "
              "bisection, and takes the step on the other rows. The losses "
              "CSV logs the dropped rows (nan_dropped).")
    # The rows of a batch, in the order the loader stacks them.
    row_kinds = (["real"] * hf_bs + [args.synth_kind] * synth_bs
                 + ["crossfade"] * cross_bs
                 + ["triplet A", "triplet B", "triplet C"]
                 * args.crossfade_triplets)

    def stop_on_nan(step, why=""):
        """Save the EMERGENCY snapshot and stop the run."""
        print(f"\n*** NaN/Inf DETECTED at step {step} ***{why}")
        emerg_path = os.path.join(
            args.save_dir, f"{args.run_name}_EMERGENCY_{step}.pth")
        save_snapshot(model, optimizer, emerg_path, step,
                      best_gap, best_gap_step, best_loss, best_loss_step,
                      ema_loss=ema_loss, ema_gap=ema_gap,
                      hf_rows_consumed=hf_rows_consumed,
                      synth_rows_consumed=synth_rows_consumed,
                      lr_schedule=lr_schedule, spike_norms=guard_history())
        csv_logger.close()
        if attn_amp_csv is not None:
            attn_amp_csv.close()
        sys.stdout.flush()
        sys.exit(1)

    skipped_in_a_row = 0
    spike_guard = (SpikeGuard(args.skip_spike_samples, args.grad_clip or 1.0)
                   if args.skip_spike_samples > 0 else None)
    if spike_guard is not None and restored.get("spike_norms"):
        # The history of the checkpoint: the reference stays the median of
        # the last clean steps, and the prior does not come back.
        spike_guard.norms = list(restored["spike_norms"])

    def guard_history():
        """The norms of the spike guard, saved with each snapshot."""
        return None if spike_guard is None else list(spike_guard.norms)

    # -- Training loop --------------------------------------------------------
    t0 = time.time()
    t_data_sum, t_fwd_sum, t_bwd_sum, t_step_sum = 0.0, 0.0, 0.0, 0.0
    timing_count = 0
    mixup_applied_count = 0
    # #421: the share of windows the filter dropped, this step and summed
    # since the last log line. None when the filter is off.
    filter_on = args.rev_norm_kind == "meanstd" and args.meanstd_z_max > 0
    dropped_share, dropped_sum = None, 0.0

    check_lr_schedule(args)
    cosine_steps = args.lr_cosine_steps or args.total_steps
    lr_schedule = None if args.lr_final is None else {
        "lr_start": args.lr, "lr_final": args.lr_final,
        "cosine_steps": cosine_steps, "warmup_steps": args.lr_warmup_steps,
        "decay_shape": args.lr_decay_shape,
        "decay_start": args.lr_decay_start, "half_life": args.lr_half_life}
    for step in range(start_step + 1, args.total_steps + 1):
        t_step_start = time.perf_counter()
        if args.lr_final is not None:
            lr_now = scheduled_lr(step, args.lr, args.lr_final,
                                  cosine_steps, args.lr_warmup_steps,
                                  args.lr_decay_shape, args.lr_decay_start,
                                  args.lr_half_life)
            for group in optimizer.param_groups:
                group["lr"] = lr_now * group.get("lr_mult", 1.0)
        model.train()
        optimizer.zero_grad()
        if nan_debug is not None:
            nan_debug.start_step(step)

        t_data_start = time.perf_counter()
        try:
            batch = next(data_iter)
        except StopIteration:
            print(f"\n=== Epoch boundary at step {step} ===")
            sys.stdout.flush()
            data_iter = iter(data_loader)
            batch = next(data_iter)

        if args.freq_emb_dim > 0 or args.seasonality_emb_dim > 0:
            x, freq_ids, seasonality_ids = batch
            freq_ids = freq_ids.to(device)
            seasonality_ids = seasonality_ids.to(device)
        else:
            x = batch
            freq_ids = None
            seasonality_ids = None

        hf_rows_consumed += hf_rows_per_step
        synth_rows_consumed += synth_rows_per_step
        x = x.to(device)
        x_loaded = x
        x = random_sign_flip(x)
        x_flipped = x

        # Optional mixup (X + freq + seasonality embeddings)
        mixup_info = ({} if nan_debug is not None or args.skip_nan_samples
                      else None)
        (x, freq_ids, freq_embs,
         seasonality_ids, seasonality_embs) = maybe_mixup(
            x, freq_ids, seasonality_ids, model, args, info=mixup_info)
        if args.skip_nan_samples:
            skip_meta = dict(
                values=x, loaded=x_loaded, row_kind=row_kinds[:x.shape[0]],
                mixup=mixup_info, freq_ids=freq_ids,
                seasonality_ids=seasonality_ids, max_z=None, split=None,
                kept=torch.arange(x.shape[0], device=x.device))
        if nan_debug is not None:
            nan_debug.note_batch(
                values=x, loaded=x_loaded, row_kind=row_kinds[:x.shape[0]],
                sign_flipped=(x_loaded != x_flipped).any(dim=1),
                mixup=mixup_info, freq_ids=freq_ids,
                seasonality_ids=seasonality_ids)
        mixup_applied = (freq_embs is not None or seasonality_embs is not None)
        if mixup_applied:
            mixup_applied_count += 1
        t_data_end = time.perf_counter()

        # Attention-amplitude diagnostic: arm the per-layer hook for THIS
        # forward only, every N steps. When --log-attn-amplitude is off,
        # log_attn_now is always False and set_active is never called with
        # True, so the hook stays a strict no-op (the layers also gate on
        # their own log_attn_amplitude=False). Drained right after the
        # forward (rows are recorded during forward, before backward).
        log_attn_now = (
            args.log_attn_amplitude
            and step % args.log_attn_amplitude_every == 0)
        if log_attn_now:
            ATTN_AMP_DIAG.set_active(True)

        t_fwd_start = time.perf_counter()
        # #409: L_rep's weight for THIS step. Constant at --rep-loss-weight
        # unless --rep-loss-weight-end sets a decay, which spans
        # --total-steps unless --rep-loss-weight-ramp-steps anchors it to a
        # fixed step. It travels as a function argument, not through
        # LOSS_SPEC, so the run's fixed base weight stays what the
        # `loss_tau_ref` diagnostic reads. The value used here is the one
        # logged to the losses CSV. The contrastive objective by row (#412)
        # reads it in its forward, so it is set before it.
        rep_w_now = linear_schedule_at_step(
            step, args.total_steps, args.rep_loss_weight,
            args.rep_loss_weight_end, args.rep_loss_weight_ramp_steps)
        use_ema = args.ema_embedding or args.ema_encoder
        use_sigreg = args.sigreg_embedding or args.sigreg_encoding
        # e_lat is captured under either SIGReg flag: it powers the u_*_e
        # mirror diagnostics (per-rank read) regardless of which term is
        # active. The all-gather below is gated narrowly on the SIGReg-on-e
        # term so a run with only --sigreg-encoding doesn't pay for a
        # gather it never consumes (#356-P4).
        want_embed = use_sigreg
        # f before the latent sphere, for SIGReg on f and the l2_raw L_align.
        want_raw = wants_raw_forecast(args)
        f_raw = None
        value_depths = None
        if row_objective:
            # #415. One reversible-norm call for the whole step: every
            # rollout depth reads the SAME statistics, so a predicted patch
            # is not rescaled by its own spread. The objective then runs the
            # cell once per depth on values, and returns depth 0's latents
            # for the diagnostics below.
            # #419: with zero left padding the normaliser marks the padded
            # values, and the objective skips them. None on every other run.
            # #412: the contrastive objective by row reads the same inputs.
            if args.rev_norm_kind == "meanstd":
                # #421: the sizes, then one split per window. loc and scale
                # read the context before the split. The value loss counts
                # the patches after it only. The contrastive terms keep
                # every real position (#412).
                x_norm, sample_sizes, target_mask = mean_std_inputs(
                    model, x, freq_ids, multi_patch_sizes,
                    short_context=args.meanstd_no_leak)
                pad_mask = model.rev_norm.pad_mask
                if args.skip_nan_samples:
                    # #421: the rows as the step reads them, for the report
                    # of a row that --skip-nan-samples drops.
                    max_z = window_max_z(x_norm, target_mask, pad_mask)
                    far = ~(max_z <= args.meanstd_z_max) if filter_on else None
                    skip_meta.update(
                        max_z=max_z, split=(~target_mask).sum(dim=(1, 2)),
                        kept=(torch.arange(len(max_z), device=x.device)
                              if far is None or bool(far.all())
                              else (~far).nonzero().view(-1)))
                if nan_debug is not None:
                    max_z = window_max_z(x_norm, target_mask, pad_mask)
                    nan_debug.note_batch(
                        x_norm=x_norm, padding=pad_mask,
                        patch_size=sample_sizes,
                        split=(~target_mask).sum(dim=1),
                        loc=model.rev_norm.mean, scale=model.rev_norm.stdev,
                        max_z=max_z, kept=(max_z <= args.meanstd_z_max
                                           if filter_on else None))
                if filter_on:
                    # A window whose target part lies far from its context
                    # leaves the batch, with every per-sample input.
                    ((x_norm, target_mask, pad_mask, sample_sizes, freq_ids,
                      freq_embs, seasonality_ids, seasonality_embs),
                     dropped_share) = drop_far_windows(
                        args.meanstd_z_max, x_norm, target_mask, pad_mask,
                        sample_sizes, freq_ids, freq_embs, seasonality_ids,
                        seasonality_embs)
                    dropped_sum += dropped_share
            else:
                x_norm = (model.rev_norm(x, mode='norm')
                          if model.rev_norm is not None else x)
                sample_sizes = (draw_patch_sizes(freq_ids, multi_patch_sizes,
                                                 x.shape[0])
                                if multi_patch_sizes else None)
                target_mask = None
                pad_mask = getattr(model.rev_norm, "pad_mask", None)
                if nan_debug is not None:
                    nan_debug.note_batch(
                        x_norm=x_norm, padding=pad_mask,
                        patch_size=sample_sizes,
                        loc=getattr(model.rev_norm, "mean", None),
                        scale=getattr(model.rev_norm, "stdev", None))
            # #417: with several patch sizes each sample reads the size its
            # frequency draws, and the batch trains one group per size.
            step_inputs = dict(
                x_norm=x_norm, sample_sizes=sample_sizes,
                target_mask=target_mask, pad_mask=pad_mask,
                start_mask=step_start_mask(args, model, target_mask),
                no_target=no_target_windows(args, target_mask),
                freq_ids=freq_ids, freq_embs=freq_embs,
                seasonality_ids=seasonality_ids,
                seasonality_embs=seasonality_embs)
            if rows_contrastive and filter_on and dropped_share == 1.0:
                # #412: every window is far. drop_far_windows kept them all
                # at zero, and no contrastive term may read one.
                step_inputs["active"] = torch.zeros(
                    x_norm.shape[0], dtype=torch.bool, device=x_norm.device)
            if args.skip_nan_samples:
                # #421: the input gradient of each row ranks the rows of a
                # bad step (rank_rows).
                step_inputs["x_norm"] = x_norm.detach().requires_grad_(True)
                # #421: the random state a pass without some rows replays.
                skip_rng = rng_state(device)
                skip_meta.update(x_norm=x_norm,
                                 patch_size=sample_sizes)
                if "partner" in mixup_info:
                    step_inputs["label_embs"] = mixed_label_embeddings(
                        model, mixup_info, skip_meta["freq_ids"],
                        skip_meta["seasonality_ids"], skip_meta["kept"])
            # The value objective (#415), or the contrastive objective by
            # row (#412). A row search of --skip-nan-samples calls it again.
            objective = step_objective(args, rep_w_now)
            row_loss, f_lat, o_lat, row_extra = (objective or value_objective)(
                model, step_inputs, args, multi_patch_sizes)
            value_depths = None if rows_contrastive else row_extra
            teacher_o_lat = row_extra.teacher if rows_contrastive else None
            e_lat = row_extra.e if rows_contrastive else None
        elif use_ema:
            res = forward_step(
                model, x,
                freq_ids=freq_ids, freq_embs=freq_embs,
                seasonality_ids=seasonality_ids,
                seasonality_embs=seasonality_embs,
                want_teacher=True, want_embed=want_embed, want_raw=want_raw)
            if want_raw:
                *res, f_raw = res
            if want_embed:
                f_lat, o_lat, teacher_o_lat, e_lat = res
            else:
                f_lat, o_lat, teacher_o_lat = res
                e_lat = None
        else:
            res = forward_step(
                model, x,
                freq_ids=freq_ids, freq_embs=freq_embs,
                seasonality_ids=seasonality_ids,
                seasonality_embs=seasonality_embs,
                want_embed=want_embed, want_raw=want_raw)
            if want_raw:
                *res, f_raw = res
            if want_embed:
                f_lat, o_lat, e_lat = res
            else:
                f_lat, o_lat = res
                e_lat = None
            teacher_o_lat = None
        if log_attn_now:
            ATTN_AMP_DIAG.set_active(False)
            attn_amp_csv.write_rows(step, ATTN_AMP_DIAG.take_rows())
        # Loss + compute_metrics ALWAYS see fp32 latents. When
        # residual-dtype is fp16/bf16 the model returns latents in that
        # dtype. Cast back here so downstream cos-sim arithmetic (loss,
        # loss_tau_ref, compute_metrics, q_random, q_naive_latent,
        # dim_usage, retrieval_auc_topk) runs in fp32. The contrastive
        # logsumexp(sims/τ) with small τ loses precision in bf16 — root
        # cause of v4/v5/v6/v9b divergences.
        f_lat = f_lat.float()
        o_lat = o_lat.float()
        if teacher_o_lat is not None:
            teacher_o_lat = teacher_o_lat.float()
        if e_lat is not None:
            e_lat = e_lat.float()
        if f_raw is not None:
            f_raw = f_raw.float()
        # #412: the contrastive objective by row returns the padding and the
        # depths of its diagnostic group.
        pad_patches = (row_extra.pad if rows_contrastive
                       else contrastive_padding(model, args))
        value_pad = (value_diagnostic_padding(model, step_inputs)
                     if args.value_space_objective else None)
        # The padding of this rank's rows, before any gather: e_lat keeps
        # them when only --sigreg-encoding reads it.
        local_pad = value_pad if pad_patches is None else pad_patches
        # Rollout depth (#373): f^(1)..f^(k), the forecaster re-applied to
        # its own output. Built from the LOCAL f_lat — the operator runs per
        # sequence — then gathered like f_lat below so every depth pools the
        # same global batch. Gradient flows through the chain (no detach).
        #
        # Same numeric path as depth 0, on purpose: the call sits at the same
        # scope as `forward_step` above (this trainer opens no outer autocast
        # — mixed precision is per-layer, `_autocast_ctx(residual_dtype)`
        # inside each decoder layer), it feeds an fp32 sequence the way the
        # encoder boundary feeds the depth-0 pass, and it runs the same
        # `forecaster_forward` under the same fp32-tail policy.
        # #415 rolls the forecast out in VALUE space instead, inside
        # `value_space_objective` above, so no latent depth is built here.
        rollout_raw = None
        if args.value_space_objective:
            rollout_lats = []
        elif rows_contrastive:
            rollout_lats = row_extra.rollout
        else:
            rollout_lats, rollout_raw = raw_rollout_depths(
                model, f_lat, o_lat, args, zero_padding(model))
        # DDP: gather latents across ranks so the contrastive loss pools
        # negatives over the GLOBAL (W*B) batch — 2-GPU @ B/2 == 1-GPU @ B.
        # Strict no-op single-GPU. Done on the fp32 latents so loss,
        # loss_tau_ref and compute_metrics all see the same global set.
        #
        # --shard-loss-on-batch: SKIP the gather → each rank's loss sees
        # only its local shard (negatives = B/world_size). Cheaper / no
        # O(global_B²) loss memory, but a DIFFERENT, weaker objective —
        # opt-in only. The default keeps the proper gathered loss.
        # average_gradients() below still averages param grads across
        # ranks (standard DDP) so the sharded objective is the mean of
        # the per-rank local losses.
        #
        # The flag picks the GATHER and nothing else. The rollout depths are
        # built above this branch and reach the loss on both paths (#373), so
        # a sharded run trains at the k it was given, on its local shard.
        if not args.shard_loss_on_batch:
            f_lat, o_lat = gather_latents(f_lat, o_lat)
            if pad_patches is not None:
                # #419: the padding pools over the same global batch.
                pad_patches = gather_mask(pad_patches)
            if value_pad is not None:
                value_pad = gather_mask(value_pad)
            # Same global pooling for every rollout depth (#373). No-op
            # single-GPU, ONE all-gather per depth under torchrun (a depth is
            # a lone tensor, so it takes the single-tensor form). A depth
            # that --train-rollout-distances leaves out is None and takes no
            # all-gather.
            rollout_lats = [gather_latent(f_j) for f_j in rollout_lats]
            if teacher_o_lat is not None:
                # Same global pooling as o_lat. The gather_latents call is a no-op
                # single-GPU. Teacher carries no grad either way.
                _dummy, teacher_o_lat = gather_latents(teacher_o_lat, teacher_o_lat)
            if e_lat is not None and args.sigreg_embedding:
                # SIGReg-on-e pools its statistic over the global batch —
                # same gather contract as the contrastive loss. Skip the
                # gather when only --sigreg-encoding is on (no SIGReg
                # consumer for e_lat). The u_*_e diagnostics are per-rank
                # marginal reads and work fine without a gather (#356-P4).
                _dummy, e_lat = gather_latents(e_lat, e_lat)
            if f_raw is not None:
                # The raw f pools over the global batch, as f_lat.
                _dummy, f_raw = gather_latents(f_raw, f_raw)
        # CPC multi-step (#316): f_lat is [B,T,C,K,H]. The loss / loss_tau_ref
        # consume the full stack. The per-batch diagnostics (compute_metrics,
        # q_*, retrieval_auc) want a single [B,T,C,H] forecaster latent, so
        # use the next-step (k=1) head — the analogue of the legacy 1-step
        # forecaster. For the transformer forecaster f1_lat IS f_lat (4-D),
        # so the diagnostic path stays byte-identical.
        f1_lat = f_lat[:, :, :, 0, :] if f_lat.dim() == 5 else f_lat
        # When learnable_tau is on, pass model.tau() (0-d tensor with grad)
        # as tau_override so gradient reaches log_inv_tau. Otherwise the
        # loss uses LOSS_SPEC.train_configuration's scalar.
        tau_tensor = model.tau() if args.learnable_tau else None
        with torch.amp.autocast('cuda', enabled=False):
            tau_tensor_loss = (tau_tensor.float()
                               if tau_tensor is not None else None)
            if args.value_space_objective:
                # The whole objective (#415): the pinball loss on the actual
                # values, already reduced over the depths. Every contrastive
                # term is refused on this path, so nothing is added to it.
                #
                # Under torchrun this loss is per-rank on purpose: it pools
                # no negatives, so the mean of the rank losses IS the global
                # loss and `average_gradients` gives the global gradient.
                loss, step_values = row_loss, no_contrastive_values()
            elif rows_contrastive:
                # #412: the objective summed its terms over its groups.
                loss, step_values = row_loss, row_extra.values
            else:
                # The contrastive objective (`contrastive_terms`), in fp32:
                # the main loss or L_align alone, the MoCo alignment (#374),
                # the CPC auxiliary (#344) and SIGReg on e and h (#355).
                step_lat = SimpleNamespace(
                    f=f_lat, o=o_lat, teacher=teacher_o_lat, e=e_lat,
                    rollout=rollout_lats, f_raw=f_raw,
                    rollout_raw=rollout_raw)
                loss, step_values = contrastive_terms(
                    model, step_lat, args, rep_w_now, tau_tensor_loss,
                    pad_patches)
        # Per-term readout for the losses CSV: the UNWEIGHTED L_pred / L_rep /
        # L_align the loss computed. A term it skipped has no key.
        loss_terms = step_values["terms"]
        cpc_aux_val = step_values["cpc_aux"]
        sigreg_e_val = step_values["sigreg_e"]
        sigreg_h_val = step_values["sigreg_h"]
        sigreg_f_val = step_values["sigreg_f"]
        # Diagnostic: the loss at a fixed τ=0.07, with no gradient
        # (`tau_reference`). #415 keeps no contrastive term, so the CSV drops
        # the column. The `auc`, `gap` and `r2_*` columns still read the
        # latents, which is what tells whether a value-trained cell separates
        # futures from pasts.
        loss_tau_ref_val = (None if args.value_space_objective
                            else tau_reference(f_lat, o_lat, pad_patches, args,
                                               teacher_o_lat))
        t_fwd_end = time.perf_counter()

        if nan_debug is not None:
            loss = nan_debug.injected(loss)
        loss_val = loss.item()
        if nan_debug is not None and nan_debug.loss_is_bad(loss_val):
            csv_logger.close()
            sys.exit(NAN_DEBUG_EXIT)
        if (math.isnan(loss_val) or math.isinf(loss_val)) \
                and not args.skip_nan_samples:
            stop_on_nan(step)

        t_bwd_start = time.perf_counter()
        if nan_debug is not None:
            nan_debug.backward_starts()
        loss.backward()
        # DDP: all_reduce(SUM)/W the param grads (== DDP's averaging). With
        # the W× from DifferentiableAllGather.backward this yields exactly
        # the single-GPU full-batch gradient. No-op single-GPU.
        average_gradients(model)
        # CF_NAN_DEBUG (#421): the gradients before the clip and the step.
        if nan_debug is not None and nan_debug.grads_are_bad(loss_val):
            csv_logger.close()
            sys.exit(NAN_DEBUG_EXIT)
        # #421 --skip-nan-samples: a non-finite step drops its bad rows.
        nan_dropped, spike_dropped, step_skipped = 0, 0, False
        step_grad_norm = None
        # #412: every window of the step is far from its context. No term
        # reads a row, so the step is skipped: no weight moves, the teacher
        # waits, and the spike guard records no norm. No row is bad, so the
        # step does not count toward MAX_SKIPPED_IN_A_ROW.
        far_skipped = rows_contrastive and "active" in step_inputs
        step_skipped = far_skipped
        # The last pass of a row search: the step trains on it, and every
        # diagnostic below reads it.
        adopted = None
        # #412: on the contrastive objective by row, the rows of the first
        # pass whose forward is not finite. The coupled terms make every
        # input gradient of their group NaN, so the search reads these.
        first_faults = row_extra.faults if rows_contrastive else None
        if args.skip_nan_samples and not is_finite_step(loss_val, model):
            if not weights_are_finite(model):
                stop_on_nan(step, " The weights are not finite, so no row "
                            "to drop can help.")
            t_skip = time.perf_counter()
            found = skip_nan_rows(model, step_inputs, args,
                                  multi_patch_sizes, skip_rng, device,
                                  step_inputs["x_norm"].grad, objective,
                                  first_faults)
            nan_dropped = announce_dropped(
                "nan", step, found, time.perf_counter() - t_skip, skip_meta,
                args)
            step_skipped = found[2] is None
            adopted = found[2]
        # #421 --skip-spike-samples: a step whose gradient norm is a spike
        # drops the rows that cause it.
        if args.skip_nan_samples and not step_skipped:
            step_grad_norm = total_grad_norm(model)
            rows_now = step_inputs["x_norm"].shape[0]
            if (spike_guard is not None
                    and spike_guard.is_spike(step_grad_norm, rows_now)):
                t_skip = time.perf_counter()
                extra = (f", grad norm {step_grad_norm:.3g} against a "
                         f"reference of {spike_guard.reference():.3g}")
                found = skip_spike_rows(model, step_inputs, args,
                                        multi_patch_sizes, skip_rng, device,
                                        spike_guard,
                                        step_inputs["x_norm"].grad, objective,
                                        first_faults)
                spike_dropped = announce_dropped(
                    "spike", step, found, time.perf_counter() - t_skip,
                    skip_meta, args, extra)
                step_skipped = found[2] is None
                step_grad_norm = None
                if not step_skipped:
                    adopted = found[2]
                    step_grad_norm = total_grad_norm(model)
            if spike_guard is not None and step_grad_norm is not None:
                spike_guard.record(step_grad_norm)
        if adopted is not None:
            loss, f_lat, o_lat, row_extra = adopted
            loss_val = loss.item()
            f1_lat, o_lat = f_lat.float(), o_lat.float()
            if rows_contrastive:
                # #412: the diagnostic group of the last pass, and its terms.
                e_lat, rollout_lats = row_extra.e, row_extra.rollout
                pad_patches, step_values = row_extra.pad, row_extra.values
                loss_terms = step_values["terms"]
                cpc_aux_val = step_values["cpc_aux"]
                sigreg_e_val = step_values["sigreg_e"]
                sigreg_h_val = step_values["sigreg_h"]
                sigreg_f_val = step_values["sigreg_f"]
                loss_tau_ref_val = tau_reference(f_lat, o_lat, pad_patches,
                                                 args, row_extra.teacher)
            else:
                value_depths = row_extra
        if step_skipped and not far_skipped:
            skipped_in_a_row += 1
            if skipped_in_a_row == MAX_SKIPPED_IN_A_ROW:
                stop_on_nan(step, f" {skipped_in_a_row} steps in a row were "
                            f"skipped, each with every row bad.")
        elif not step_skipped:
            skipped_in_a_row = 0
        grad_norm = None
        if args.grad_clip is not None and not step_skipped:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                       args.grad_clip)
        if not step_skipped:
            optimizer.step()
        if nan_debug is not None and nan_debug.weights_are_bad(loss_val,
                                                               grad_norm):
            csv_logger.close()
            sys.exit(NAN_DEBUG_EXIT)
        # Clamp learnable τ after the step (CLIP convention). No-op when
        # learnable_tau=False.
        if args.learnable_tau:
            with torch.no_grad():
                model.clamp_log_inv_tau()
        # EMA-teacher update (#353): pull teacher params one fraction of the way
        # toward the just-stepped student, θ_T = α·θ_T + (1−α)·θ_S. α is
        # constant unless --ema-tau-end sets a schedule (#388), which
        # spans --total-steps unless --ema-tau-ramp-steps anchors it to a
        # fixed step (#393). --ema-tau-shape gives its shape: linear
        # (default) or cosine. The value used here is the one logged to the
        # losses CSV below.
        ema_tau_now = None
        if use_ema:
            ema_tau_now = ema_tau_at_step(
                step, args.total_steps, args.ema_tau, args.ema_tau_end,
                args.ema_tau_ramp_steps, args.ema_tau_shape)
            # A skipped step (#412) moves no weight, so the teacher waits.
            if not step_skipped:
                model.update_teacher(ema_tau_now)
        t_bwd_end = time.perf_counter()
        t_step_end = time.perf_counter()

        t_data_sum += (t_data_end - t_data_start)
        t_fwd_sum += (t_fwd_end - t_fwd_start)
        t_bwd_sum += (t_bwd_end - t_bwd_start)
        t_step_sum += (t_step_end - t_step_start)
        timing_count += 1

        with torch.no_grad():
            rows = f1_lat.shape[0]
            keep = clean_rows(value_pad if pad_patches is None else pad_patches,
                              rows)
            f1_lat, o_lat = f1_lat[keep], o_lat[keep]
            if e_lat is not None:
                e_lat = e_lat[keep if e_lat.shape[0] == rows
                              else clean_rows(local_pad, e_lat.shape[0])]
            rollout_lats = [None if f_j is None else f_j[keep]
                            for f_j in rollout_lats]
            val_ff, val_fp, val_tp, val_cb = compute_metrics(f1_lat, o_lat, CLD)
            # Per-batch backbone diagnostic metrics. Convention matches
            # experiments/2026-05-05_exp_qhead_improvements/scripts/eval_backbone_metrics.py:
            # f_lat is forecaster output, o_lat is encoder ("h"). Same shapes
            # (B, T, C, H) so the slicing here mirrors the eval script.
            f_det = f1_lat.detach()
            o_det = o_lat.detach()
            T_lat = f_det.shape[1]
            q_r = q_random(f_det[:, :T_lat - 1], o_det[:, 1:T_lat]).item()
            q_n = q_naive_latent(
                f_det[:, :T_lat - 1], o_det[:, 1:T_lat],
                o_det[:, :T_lat - 1]).item()
            u_t = dim_usage(o_det, axis=1).item()
            u_b = dim_usage(o_det, axis=0).item()
            # Cross-(batch × time) dim-usage on h_t (#363). Pools (B, T)
            # into one sample axis — SIGReg's own pooling — so the dim-
            # usage panel reports what SIGReg actually regularises.
            u_bt = u_batchtime(o_det).item()
            # Mirror metrics on the patch-embedding e_t (#355). Without
            # --sigreg-embedding / --sigreg-encoding the trainer never
            # captures e_lat, so leave the CSV columns blank (None).
            if e_lat is not None:
                e_det = e_lat.detach()
                u_t_e = dim_usage(e_det, axis=1).item()
                u_b_e = dim_usage(e_det, axis=0).item()
                u_bt_e = u_batchtime(e_det).item()
            else:
                u_t_e = None
                u_b_e = None
                u_bt_e = None
            ret = retrieval_auc_topk(f_det[:, :T_lat - 1], o_det)
            # Per-depth forecast error (#373): does the composed forecaster
            # improve with training, and does depth 0 pay for it? Blank
            # (None) on a k = 0 run, whose depth-0 curve is 1 − ff.
            if not args.train_rollout_depth:
                cos_err_depths = None
            elif args.value_space_objective:
                # #415: the per-depth columns hold the VALUE error, the
                # pinball loss of each forecast step against the actual
                # values. `val_err_d*` in the CSV header.
                cos_err_depths = [v.item() for v in value_depths]
            else:
                # A depth that --train-rollout-distances leaves out stays
                # None, and its error too. The CSV has no column for it.
                cos_err_depths = rollout_cos_error(
                    f_det, o_det, [None if f_j is None else f_j.detach()
                                   for f_j in rollout_lats])
            r2_random_val = 1.0 - q_r
            r2_naive_val = 1.0 - q_n
            auc_val = ret["auc"].item()
            top1_val = ret["top1"].item()
            top3_val = ret["top3"].item()
        gap_val = val_ff - val_fp
        # (1 - ff) / (1 - fp). Lower is better: ff -> 1 makes the numerator
        # vanish, fp -> 0 pushes the denominator toward 1. Clamp denominator
        # away from 0 so a one-shot val_fp ≈ 1 (degenerate state) doesn't
        # produce inf in the CSV.
        gap_ratio_val = (1.0 - val_ff) / max(1e-6, 1.0 - val_fp)

        if step_skipped:
            pass  # #421: a skipped step leaves the running means alone.
        elif ema_loss is None:
            ema_loss = loss_val; ema_gap = gap_val
        else:
            d = args.ema_decay
            ema_loss = d * ema_loss + (1 - d) * loss_val
            ema_gap  = d * ema_gap  + (1 - d) * gap_val

        csv_logger.log(step, loss_val, gap_val, gap_ratio_val, val_ff, val_fp,
                       val_tp, val_cb, hf_rows_consumed, synth_rows_consumed,
                       mixup_applied,
                       r2_random_val, r2_naive_val, u_t, u_b,
                       auc_val, top1_val, top3_val,
                       loss_tau_ref=loss_tau_ref_val,
                       cpc_aux=(cpc_aux_val if args.cpc_infonce_weight > 0
                                else None),
                       sigreg_e=(sigreg_e_val
                                 if args.sigreg_embedding else None),
                       sigreg_h=(sigreg_h_val
                                 if args.sigreg_encoding else None),
                       sigreg_f=(sigreg_f_val
                                 if args.sigreg_forecast else None),
                       u_temporal_e=u_t_e, u_batch_e=u_b_e,
                       u_batchtime=u_bt, u_batchtime_e=u_bt_e,
                       ema_tau=ema_tau_now,
                       rep_w=(rep_w_now
                              if args.loss_shape in REP_WEIGHT_SHAPES
                              and not args.no_main_contrastive_loss
                              else None),
                       l_pred=loss_terms.get('l_pred'),
                       l_rep=loss_terms.get('l_rep'),
                       l_align=loss_terms.get('l_align'),
                       cos_err_depths=cos_err_depths,
                       meanstd_dropped=dropped_share,
                       nan_dropped=(nan_dropped if args.skip_nan_samples
                                    else None),
                       spike_dropped=(spike_dropped
                                      if args.skip_spike_samples > 0 else None),
                       grad_norm=step_grad_norm,
                       patch_rms=(getattr(model, "last_patch_rms", None)
                                  if args.patch_rms_weight > 0 else None),
                       l_joint=loss_terms.get('l_joint'), terms=loss_terms)

        if step % args.log_every == 0 and is_main_process():
            elapsed = time.time() - t0
            sps = (step - start_step) / elapsed
            eta = (args.total_steps - step) / sps / 3600
            tau_str = ""
            if args.learnable_tau:
                tau_str = f"  τ={float(model.tau().detach()):.4f}"
            if args.cpc_infonce_weight > 0:
                tau_str += f"  cpc={cpc_aux_val:.4f}"
            if filter_on:
                tau_str += f"  dropped={100 * dropped_sum / timing_count:.2f}%"
            if args.patch_rms_weight > 0:
                tau_str += (f"  patch_rms="
                            f"{getattr(model, 'last_patch_rms', float('nan')):.3f}")
            # A run whose first steps were all skipped (#421, #412) holds
            # no running mean yet.
            ema_loss_str = "-" if ema_loss is None else f"{ema_loss:.4f}"
            ema_gap_str = "-" if ema_gap is None else f"{ema_gap:.4f}"
            print(f"[{step:>7d}] loss={loss_val:.4f}  ema_loss={ema_loss_str}  "
                  f"gap={gap_val:.4f}  ema_gap={ema_gap_str}  "
                  f"mixup={mixup_applied_count}/{timing_count}  "
                  f"{sps:.1f} sps  ETA {eta:.1f}h{tau_str}")
            print(f"              R²_rand={r2_random_val:.4f}  "
                  f"R²_naive={r2_naive_val:.4f}  "
                  f"U_t={u_t:.4f}  U_b={u_b:.4f}  "
                  f"AUC={auc_val:.4f}  Top1={top1_val:.4f}")
            n = timing_count
            print(f"  timing: data={t_data_sum/n*1000:.1f}ms  "
                  f"fwd={t_fwd_sum/n*1000:.1f}ms  "
                  f"bwd={t_bwd_sum/n*1000:.1f}ms  "
                  f"total={t_step_sum/n*1000:.1f}ms")
            sys.stdout.flush()
            t_data_sum, t_fwd_sum, t_bwd_sum, t_step_sum = 0.0, 0.0, 0.0, 0.0
            timing_count = 0
            mixup_applied_count = 0
            dropped_sum = 0.0

            if ema_gap is not None and ema_gap > best_gap:
                best_gap, best_gap_step = ema_gap, step
                path = os.path.join(args.save_dir, f"{args.run_name}_best_gap.pth")
                save_snapshot(model, optimizer, path, step,
                              best_gap, best_gap_step, best_loss, best_loss_step,
                              ema_loss=ema_loss, ema_gap=ema_gap,
                              hf_rows_consumed=hf_rows_consumed,
                              synth_rows_consumed=synth_rows_consumed,
                          lr_schedule=lr_schedule, spike_norms=guard_history())
            if ema_loss is not None and ema_loss < best_loss:
                best_loss, best_loss_step = ema_loss, step
                path = os.path.join(args.save_dir, f"{args.run_name}_best_loss.pth")
                save_snapshot(model, optimizer, path, step,
                              best_gap, best_gap_step, best_loss, best_loss_step,
                              ema_loss=ema_loss, ema_gap=ema_gap,
                              hf_rows_consumed=hf_rows_consumed,
                              synth_rows_consumed=synth_rows_consumed,
                          lr_schedule=lr_schedule, spike_norms=guard_history())

        if should_snapshot(step, args.save_every, _extra_save_steps):
            path = os.path.join(args.save_dir, f"{args.run_name}_{step // 1000}k.pth")
            save_snapshot(model, optimizer, path, step,
                          best_gap, best_gap_step, best_loss, best_loss_step,
                          ema_loss=ema_loss, ema_gap=ema_gap,
                          hf_rows_consumed=hf_rows_consumed,
                          synth_rows_consumed=synth_rows_consumed,
                          lr_schedule=lr_schedule, spike_norms=guard_history())

        if args.traj_save_every > 0 and step % args.traj_save_every == 0:
            path = os.path.join(args.save_dir, f"{args.run_name}_step{step}.pth")
            save_snapshot(model, optimizer, path, step,
                          best_gap, best_gap_step, best_loss, best_loss_step,
                          ema_loss=ema_loss, ema_gap=ema_gap,
                          hf_rows_consumed=hf_rows_consumed,
                          synth_rows_consumed=synth_rows_consumed,
                          lr_schedule=lr_schedule, spike_norms=guard_history())

        if latent_drift_probe is not None and drift_every > 0 \
                and step % drift_every == 0:
            latent_drift_probe.probe(model, step)

    path = os.path.join(args.save_dir, f"{args.run_name}_final.pth")
    save_snapshot(model, optimizer, path, args.total_steps,
                  best_gap, best_gap_step, best_loss, best_loss_step,
                  ema_loss=ema_loss, ema_gap=ema_gap,
                  hf_rows_consumed=hf_rows_consumed,
                  synth_rows_consumed=synth_rows_consumed,
                  lr_schedule=lr_schedule, spike_norms=guard_history())
    if latent_drift_probe is not None:
        # One final probe at total_steps so the CSV covers the run's tail.
        if latent_drift_probe.prev_step != args.total_steps:
            latent_drift_probe.probe(model, args.total_steps)
        latent_drift_probe.close()
    csv_logger.close()
    if attn_amp_csv is not None:
        attn_amp_csv.close()
    total = time.time() - t0
    if is_main_process():
        print(f"\nDone in {total/3600:.1f}h. "
              f"Best gap={best_gap:.4f} at step {best_gap_step}, "
              f"Best loss={best_loss:.4f} at step {best_loss_step}")
    # Barrier + tear down the process group so all ranks exit cleanly
    # (no-op single-GPU).
    cleanup_distributed()


if __name__ == "__main__":
    main()
