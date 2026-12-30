"""Train a backbone of the paper.

    python3 train.py                          # the default: dark green on the Timestral mix
    python3 train.py --mix paper              # dark green, the model of the paper
    python3 train.py --loss contrastive       # the single contrastive loss, tau = 0.3
    python3 train.py --loss values            # the Moirai-style value-space baseline
    python3 train.py --teacher none --rep-weight 0 --sigreg-t 1   # no teacher, SIGReg on the time axis
    python3 train.py --teacher none --rep-weight 0 --sigreg-h 0 --sigreg-batch 1   # SIGReg of h on the batch axis
    python3 train.py --teacher none --rep-weight 0 --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1

Each step: a batch of real and synthetic windows, the forward of the student and of the EMA
teacher, the loss, one AdamW step, the EMA update. With --teacher none, the loss reads the
student only, and the step has no teacher. The losses CSV, the numbered saves and the resume
make a run of 166,000 steps on a rented box safe.
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch

import data
import kernels
import loss as L
import model as M
import timestral_blocks as TB

# The data of a step: the shares of the synthetic rows. A flag on the command line wins over the
# value of the mix. timestral: the real rows, forked ARMA rows, composite rows, and crossfade
# rows that blend 2 rows of the step (the Timestral runs). paper: the real rows, forked ARMA
# rows, and crossfade triplets of real rows (dark green). The paper runs also had DropKey 0.7 and
# the learned time-scale embedding, which are not the defaults now: the paper mix sets them, so
# each paper command of README.md trains the paper model. real: no synthetic row.
MIXES = {
    "timestral": dict(arma_ratio=0.0, composite_ratio=0.1, crossfade_ratio=0.1, triplets=0),
    "paper": dict(arma_ratio=2 / 256, composite_ratio=0.0, crossfade_ratio=0.0, triplets=1, dropkey=0.7,
                  time_scale_embedding="learned"),
    "real": dict(arma_ratio=0.0, composite_ratio=0.0, crossfade_ratio=0.0, triplets=0),
}
# The defaults of all trainings (issue #513): no DropKey, no time-scale embedding.
DEFAULTS = dict(dropkey=0.0, time_scale_embedding="zero")
# The blocks of each backbone. A flag wins over the backbone, which wins over the loss. timestral:
# the blocks of Timestral, with our conv of kernel 3 (--conv-kernel) and our latent sphere on h and f
# (--latent-sphere). Its heads have the head size of Timestral (64), and its flags of TIMESTRAL_FLAGS
# turn our blocks on again.
ARCHS = {
    "ours": dict(heads=8, norm="ewma", patch_embedding="gru", dropout=0.1),
    "timestral": dict(norm="timestral", patch_embedding="timestral", dropout=0.0, latent_sphere="true",
                      mup="false", completep="false", qk_norm="false", attn_out_norm="false", block_norm="rms",
                      ffn="swiglu"),
}
TIMESTRAL_FLAGS = ("query_tokens", "forecast_block", "qk_norm", "attn_out_norm", "block_norm", "ffn", "mup",
                   "completep", "mup_base_width", "mup_base_layers", "mup_init_input", "mup_init_output")
# --query-tokens (#513): random forecast blocks of 1 to --forecast-block patches tile each window, as in
# Timestral. The default block is 1 of each FORECAST_PART patches of the window (12.5 %), the share of
# Timestral (32 of 256): 8 patches of a window of 1,024 values, 32 of 4,096. One pooled term of each loss
# over all the query tokens replaces the 4 terms of the horizons of our forecaster. It has 4 times the
# weight of one horizon (40 x L_align, 4 x the joint loss): thus the loss keeps the size of the loss of
# our forecaster.
FORECAST_PART, POOLED_WEIGHT = 8, 4.0
PATCH = 16                  # the values of a patch: the default of --patch
HORIZONS = 4                # our forecaster: the patches ahead that the loss forecasts
RESIDUAL_VARIANCE = 0.72    # --residual-variance: the mean c of [S64], [E+Lrep] and [F+Lrep] at 80k
# The recipe of each loss. A flag on the command line wins over the value of the recipe. These
# values are not flags: the precision of the attention, the feed-forward net and the convolution,
# the muP rule of our backbone (that of the paper runs) and the gradient clip (0: none). The flags of the
# Timestral backbone give its muP rule (check_mup). teacher: the target of the latent losses (--teacher), ema
# (the EMA teacher). tau: the temperature of the contrastive fraction and of L_rep (--tau).
# values: the Moirai-style baseline of the paper, with 5 patch sizes and their value heads. It has
# no teacher, and it reads none of the flags of LATENT_FLAGS.
_OURS = dict(width=320, encoder_layers=6, forecaster_layers=6, schedule="constant", latent_sphere="true",
             ema_tau=0.99995, ema_schedule="ramp", sigreg_e=1.0, sigreg_h=1.0, sigreg_t=0.0, sigreg_batch=0.0,
             sigreg_residual=0.0, residual_variance=RESIDUAL_VARIANCE,
             residual_before_sphere="false", sigreg_f_t=0.0, sigreg_f_batch=0.0, negatives=L.NEGATIVES,
             horizon_weights="equal", precision="bf16", mup_rule=M.PAPER_RULE, teacher="ema", grad_clip=0.0,
             align_stop_gradient="false")
LOSSES = {
    "align": dict(_OURS, align_weight=10.0, rep_weight=0.1, tau=1.0),
    "contrastive": dict(_OURS, align_weight=0.0, tau=0.3, contrastive_weight=POOLED_WEIGHT, representation_pair="true",
                        forecast_negatives="forecasts-rows"),
    "values": dict(width=384, encoder_layers=3, forecaster_layers=3, schedule="cosine",
                   latent_sphere="false", precision="fp32", mup_rule=None, grad_clip=1.0),
}
LATENT_FLAGS = ("teacher", "ema_tau", "ema_schedule", "sigreg_e", "sigreg_h", "sigreg_t", "sigreg_batch", "negatives",
                "sigreg_residual", "residual_variance", "residual_before_sphere",
                "sigreg_f_t", "sigreg_f_batch",
                "horizon_weights", "align_weight", "sigreg_lambda", "align_stop_gradient",
                "rep_weight", "contrastive_weight", "tau")
# The weights of the SIGReg terms (latent_objective).
SIGREG_WEIGHTS = ("sigreg_e", "sigreg_h", "sigreg_t", "sigreg_batch", "sigreg_residual", "sigreg_f_t", "sigreg_f_batch")
# The flags that give the rate of each step (lr_at). Each save records them, and check_resume reads them.
RATE_FLAGS = ("schedule", "steps", "lr", "warmup")
# The arguments of the model (M.config_of) that do not have the name of their flag.
RENAMED_FLAGS = dict(conv="conv_kernel", sphere="latent_sphere", labels="time_scale_embedding",
                     block_size="forecast_block")
# The model flags that an --init-from can change: the training window and its forecast blocks change no weight.
WINDOW_FLAGS = ("window", "forecast-block")
MUP = dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
EMA_TAU_END = 1.0           # --ema-schedule ramp: the EMA momentum ramps to 1 over the run
MIXUP_ALPHA = 0.2
BETAS, WEIGHT_DECAY, EPS = (0.9, 0.98), 0.1, 1e-8


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=166000, help="the length of the run")
    p.add_argument("--batch-size", type=int, default=256, help="the rows of a step, all kinds together")
    p.add_argument("--seed", type=int, default=20260520)
    p.add_argument("--mix", choices=MIXES, default="timestral")
    p.add_argument("--arma-ratio", type=float, help="the share of forked ARMA rows")
    p.add_argument("--composite-ratio", type=float, help="the share of composite rows (timestral)")
    p.add_argument("--crossfade-ratio", type=float, help="the share of crossfade rows (timestral)")
    p.add_argument("--triplets", type=int, help="the crossfade triplets of a step (paper)")
    p.add_argument("--mixup-p", type=float, default=0.3)
    p.add_argument("--loss", choices=LOSSES, default="align")
    p.add_argument("--arch", choices=ARCHS, default="ours",
                   help="the backbone: ours, or timestral (the blocks of Timestral in our model)")
    p.add_argument("--query-tokens", action="store_true",
                   help="timestral: the forecaster reads a query token for each patch, in random forecast blocks of "
                        "1 to --forecast-block patches (Timestral), with one pooled term of each loss. Without it, "
                        "the forecaster rolls out as ours")
    p.add_argument("--forecast-block", type=int,
                   help="--query-tokens: the longest forecast block, in patches, 1 to the patches of --window - 1. "
                        "Default: 12.5 %% of the patches of the window (8 of 64, 32 of 256)")
    p.add_argument("--window", type=int, default=data.WINDOW,
                   help="the values of a row, a multiple of --patch (1024). Another value needs --arch timestral")
    p.add_argument("--late-queries", choices=("on", "off"),
                   help="--arch timestral: the query tokens of a row that starts after its series. off (the default): "
                        "active only when they read a valid key of their row, the rule of the incident of 2026-12-10. "
                        "on: active, as in Timestral (their gradient grows with no bound in our model). A --resume "
                        "keeps the setting of its save")
    p.add_argument("--patch", type=int, default=PATCH, choices=(16, 32),
                   help="the values of a patch (16). 32 needs --arch timestral: a row of 8,192 values then has 256 "
                        "patches, as in Timestral. A save keeps it, and the head and the score read it")
    p.add_argument("--width", type=int)
    p.add_argument("--encoder-layers", type=int)
    p.add_argument("--forecaster-layers", type=int)
    p.add_argument("--heads", type=int, help="ours: 8. timestral: width / 64")
    p.add_argument("--patch-embedding", choices=("gru", "timesfm", "timestral"), help="ours: gru")
    p.add_argument("--norm", choices=("ewma", "instance", "timestral"), help="ours: ewma")
    p.add_argument("--time-scale-embedding", choices=("learned", "zero"), help="zero (paper mix: learned)")
    p.add_argument("--latent-sphere", choices=("true", "false"),
                   help="true (--loss values: false): the forecaster reads the latents h at the norm sqrt(width), and "
                        "gives f at this norm. SIGReg reads e and h before the sphere. ours: e also goes on the sphere "
                        "before the encoder. timestral: e and the query tokens stay as they are. false: the Timestral "
                        "backbone of the runs before this default")
    p.add_argument("--conv-kernel", type=int, default=3)
    p.add_argument("--dropkey", type=float, help="0 (paper mix: 0.7)")
    p.add_argument("--dropout", type=float, help="ours: 0.1. timestral: 0")
    p.add_argument("--qk-norm", choices=("true", "false"), help="timestral: our RMSNorm of Q and K (false)")
    p.add_argument("--attn-out-norm", choices=("true", "false"),
                   help="timestral: our RMSNorm of the output of the attention (false)")
    p.add_argument("--block-norm", choices=("rms", "layer"),
                   help="timestral: the norm before the attention and the feed-forward net (rms)")
    p.add_argument("--ffn", choices=("swiglu", "gelu"), help="timestral: the feed-forward net (swiglu)")
    p.add_argument("--mup", choices=("true", "false"),
                   help="timestral: muP (false), the width rules of muP and the depth rule of Depth-muP (README.md). "
                        "It excludes --completep. It needs --heads that divides --mup-base-width into heads of a "
                        "multiple of 4 values, for example --heads 8 at the base width 64")
    p.add_argument("--completep", choices=("true", "false"),
                   help="timestral: CompleteP (false), its width and depth rules with alpha = 1 (README.md). It "
                        "excludes --mup. The same base flags and needs as --mup")
    p.add_argument("--mup-base-width", type=int,
                   help=f"--mup true or --completep true: the width of the base model ({MUP['base_width']}), with the "
                        "heads of --heads. At the base width and the base depth, the attention scale is that of no "
                        "muP, and each weight keeps its rate, its weight decay and its AdamW epsilon")
    p.add_argument("--mup-base-layers", type=int,
                   help=f"--mup true or --completep true: the layers of each stack of the base model "
                        f"({MUP['base_layers']}). In a stack of L layers, --mup multiplies each residual branch, and "
                        "the rate of each weight matrix of a branch, by sqrt(base / L) (Depth-muP). --completep "
                        "multiplies each residual branch by base / L, and the AdamW epsilon of the block by base / L")
    p.add_argument("--mup-init-input", type=float,
                   help=f"--mup true or --completep true: the factor of the init of the input weights of the patch "
                        f"embedding ({MUP['init_input']}). 1: the init of no muP")
    p.add_argument("--mup-init-output", type=float,
                   help=f"--mup true or --completep true: the factor of the init of the output weights of the last "
                        f"layer of each stack ({MUP['init_output']}: 0 at init). 1: the init of no muP. With "
                        "--mup-base-width and --mup-base-layers at the shape of the model and both factors at 1, the 2 "
                        "rules change nothing")
    p.add_argument("--teacher", choices=("ema", "none"),
                   help="the target of the latent losses. ema (the default): the EMA teacher, with a stop-gradient. "
                        "none: no teacher. L_align reads the student h of the same forward, with its gradient. none "
                        "needs --loss align and --rep-weight 0, and it refuses --ema-tau and --ema-schedule")
    p.add_argument("--align-stop-gradient", choices=("true", "false"),
                   help="false (the default). true: with --teacher none, L_align stops the gradient into its target "
                        "h_{t+1}, as the EMA teacher does. f_t keeps its gradient, and the SIGReg terms keep theirs")
    p.add_argument("--ema-tau", type=float,
                   help="the EMA momentum (0.99995). 0: the teacher copies the student")
    p.add_argument("--ema-schedule", choices=("ramp", "constant"),
                   help="the EMA momentum of each step: a linear ramp from --ema-tau to 1 at the last step (ramp). "
                        "constant: --ema-tau at each step")
    p.add_argument("--sigreg-e", type=float, help="the weight of SIGReg on e (1)")
    p.add_argument("--sigreg-h", type=float, help="the weight of SIGReg on h (1)")
    p.add_argument("--sigreg-t", type=float,
                   help="the weight of SIGReg of h on the time axis (0: off). Each row and channel gives one statistic "
                        "of SIGReg over its real latents, and the term is their mean over the rows with 2 real latents "
                        "or more. It reads the projections of SIGReg on h. The losses CSV logs sigreg_t")
    p.add_argument("--sigreg-batch", type=float,
                   help="the weight of SIGReg of h on the batch axis (0: off). Each patch gives one statistic of "
                        "SIGReg over the real latents of all the rows and channels of the batch at that patch, and "
                        "the term is their mean over the patches with 2 real latents or more. It reads the projections "
                        "of SIGReg on h. The losses CSV logs sigreg_batch")
    p.add_argument("--sigreg-residual", type=float,
                   help="the weight of SIGReg of the forecast residual r = sphere(h_{t+1}) - f_t on the batch axis "
                        "(0: off), with the target N(0, c/K) of --residual-variance. f_t: the forecast of h_{t+1} at "
                        "the horizon 1, from one more pass of the query tokens with blocks of 1 patch and no gradient: "
                        "only the encoder gets the gradient of r. It needs --query-tokens and --latent-sphere true, "
                        "reads the projections of SIGReg on h, and the losses CSV logs sigreg_residual")
    p.add_argument("--residual-before-sphere", choices=("true", "false"),
                   help="true: r of --sigreg-residual compares h and f before the sphere of the forecaster: "
                        "r = h_{t+1} - f_t, with f_t the output of the forecaster after its RMSNorm (false: "
                        "sphere(h_{t+1}) - f_t on the sphere)")
    p.add_argument("--sigreg-f-t", type=float,
                   help="the weight of SIGReg of f on the time axis (0: off): the term of --sigreg-t on f, the "
                        "query tokens of the training pass before the sphere of the forecaster (after its RMSNorm), "
                        "with their gradient, over the forecasts of L_align. It needs --query-tokens and "
                        "--latent-sphere true, reads the projections of SIGReg on h, and the losses CSV logs "
                        "sigreg_f_t")
    p.add_argument("--sigreg-f-batch", type=float,
                   help="the weight of SIGReg of f on the batch axis (0: off): the term of --sigreg-batch on f "
                        "before the sphere, as --sigreg-f-t. The losses CSV logs sigreg_f_batch")
    p.add_argument("--residual-variance", type=float,
                   help=f"c of --sigreg-residual ({RESIDUAL_VARIANCE:g}): the variance of each coordinate of r. "
                        "sphere(h) and f lie on the sphere of radius sqrt(K), thus c is a share of their variance")
    p.add_argument("--contrastive-weight", type=float,
                   help="--loss contrastive --query-tokens: the weight of the pooled contrastive term "
                        f"({POOLED_WEIGHT:g}, the weight of the 4 horizons of our forecaster)")
    p.add_argument("--tau", type=float,
                   help="the temperature of the contrastive fraction (contrastive: 0.3) and of L_rep (align: 1)")
    p.add_argument("--representation-pair", choices=("true", "false"),
                   help="--loss contrastive: the pair (h_t, h^T_t) in the numerator and in the denominator of the "
                        "contrastive fraction (true). false: the forecast pair is the only positive pair")
    p.add_argument("--forecast-negatives", choices=L.FORECAST_NEGATIVES,
                   help="--loss contrastive: the negatives of the forecast f_t in the contrastive fraction. "
                        "forecasts-rows (the default): the next forecasts and the other rows (forecasts, rows). "
                        "matched: for each negative "
                        "(h_{t+1}, h^T_x) of h, the negative (f_t, h^T_x), thus f_t has as many negatives as h_t")
    p.add_argument("--align-weight", type=float,
                   help="the weight of L_align at each horizon (align: 10). The pooled term of --query-tokens has "
                        f"{POOLED_WEIGHT:g} times this weight")
    p.add_argument("--lambda", dest="sigreg_lambda", type=float,
                   help="the share of SIGReg in the loss, above 0 and below 1 (off): lambda x (the SIGReg terms at "
                        "their weights) + (1 - lambda) x L_align, with L_align at the weight 1. It needs --loss align, "
                        "--rep-weight 0 and --query-tokens, and refuses --align-weight")
    p.add_argument("--rep-weight", type=float, help="the weight of L_rep (align: 0.1)")
    p.add_argument("--rep-positive", choices=L.REP_POSITIVES,
                   help="--loss align: the positive of L_rep. pair (the default): the cosine of (h_t, h^T_t). "
                        "constant: the cosine 1 with no gradient, thus L_rep pushes the negatives only")
    p.add_argument("--covariates", action="store_true",
                   help="--arch timestral --query-tokens: each GiftEvalPretrain draw is one series, its target rows "
                        "and its past covariate rows (past_feat_dynamic_real). The variate attention reads the rows "
                        "of a series, and a past covariate row reads no target row. A past covariate row is no anchor "
                        "of L_align. It stays in L_rep and SIGReg. In the contrastive loss, it is an anchor h_t and "
                        "no anchor f_t: no forecast pair, and its h negatives in the pooled negatives")
    p.add_argument("--negatives", type=lambda s: tuple(s.split(",")),
                   help="the negative families (all): channels (the other channels of the row), times (the "
                        "other times of the series), series (each time of the other series), forecasts "
                        "(the next forecasts), rows (the other rows at the same time). L_rep reads the "
                        "first 3")
    p.add_argument("--horizons", type=int,
                   help=f"our forecaster: the patches ahead that the loss forecasts ({HORIZONS})")
    p.add_argument("--horizon-weights", choices=("equal", "halving"),
                   help="the weight of horizon i, from i = 0: 1 (equal, the default), or 1/2^i (halving)")
    p.add_argument("--channels", type=int, default=1, help="the windows (channels) of a row")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=10000)
    p.add_argument("--schedule", choices=("constant", "cosine", "linear"),
                   help="the rate after the linear warmup of --warmup steps. constant (the default): --lr at each "
                        "step. cosine (the default of --loss values): a cosine from --lr to 0 at the last step "
                        "(--steps). linear (D2Z): a linear decay from --lr to 0 at the last step (--steps). With "
                        "linear, a --resume needs the --schedule, --steps, --lr and --warmup of its save")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", choices=("true", "false"),
                   help="--arch timestral on a GPU: torch.compile of each layer, with the numbers of the layers to the "
                        "bf16 rounding (default: true, also with --dropout). The first step compiles for about 1 "
                        "minute")
    p.add_argument("--kernels", choices=("fused", "torch"), default="fused",
                   help="the series negatives, the sums of SIGReg and the time attention of --arch timestral: fused (the "
                        "kernels of kernels.py on a GPU) or torch (the code of loss.py and "
                        "scaled_dot_product_attention). DropKey and a head size other than 16, 24, 32, 64 or 128 run "
                        "the attention of torch. --dropout runs the attention of torch at a head size other than 24 or "
                        "32")
    p.add_argument("--run-name", default="run")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--save-at", default="250,1000,166000",
                   help="more steps with a numbered save <run>_<k>k.pth, one in each block of 1,000 steps")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--resume", help="a numbered save; its _optimizer.pth must exist")
    p.add_argument("--init-from",
                   help="a save <run>_<k>k.pth: a new run starts at step 0 from all its weights, the EMA teacher "
                        "included. The AdamW, the rates, the stream (--seed) and the row counts are new. The command "
                        "needs the model flags of the save. Only --window and --forecast-block can change: the run and "
                        "its saves then have those of the command. A --resume of the new run can keep this flag: it "
                        "reads the weights of its own save only, which must record the same --init-from")
    p.add_argument("--reseed-gpu", action="store_true",
                   help="a --resume starts the generator of the GPU (the sign flips, the mixup partners, the "
                        "projections of SIGReg) again from --seed, as the code before this flag. Without it, the "
                        "generator continues from its state in the save")
    p.add_argument("--data-root", help="a local copy of GiftEvalPretrain that the stream reads in place of the Hub "
                                       "(README.md gives the download)")
    p.add_argument("--data-index", help="the record-batch index of --data-root")
    a = p.parse_args(argv)
    if a.contrastive_weight is not None and (a.loss != "contrastive" or not a.query_tokens):
        p.error("--contrastive-weight needs --loss contrastive and --query-tokens")
    if a.representation_pair is not None and a.loss != "contrastive":
        p.error("--representation-pair needs --loss contrastive")
    if a.forecast_negatives is not None and a.loss != "contrastive":
        p.error("--forecast-negatives needs --loss contrastive")
    if a.forecast_negatives == "matched" and set(a.negatives or ()) & {"forecasts", "rows"}:
        p.error("--forecast-negatives matched has no forecasts and no rows family: --negatives selects channels, times "
                "and series")
    given = ["--" + k.replace("_", "-") for k in TIMESTRAL_FLAGS
             if getattr(a, k) is not None and getattr(a, k) is not False]
    horizon_flags = [f"--{k.replace('_', '-')}" for k in ("horizons", "horizon_weights") if getattr(a, k) is not None]
    if a.patch != PATCH and a.arch != "timestral":
        p.error(f"--patch {a.patch} needs --arch timestral")
    if a.window % a.patch or a.window < 2 * a.patch:
        p.error(f"--window: a multiple of {a.patch} values (--patch), with 2 patches or more")
    ema_flags = [f"--{k.replace('_', '-')}" for k in ("ema_tau", "ema_schedule") if getattr(a, k) is not None]
    if a.residual_before_sphere == "true" and not a.sigreg_residual:
        p.error("--residual-before-sphere true needs --sigreg-residual above 0")
    if a.residual_before_sphere == "true" and a.residual_variance is None:
        p.error("--residual-before-sphere true needs --residual-variance: the default c is that of r on the sphere")
    align_given = a.align_weight is not None
    for preset in (ARCHS[a.arch], LOSSES[a.loss], MIXES[a.mix], DEFAULTS, {f"mup_{k}": v for k, v in MUP.items()},
                   dict(horizons=HORIZONS, forecast_block=max(1, a.window // a.patch // FORECAST_PART))):
        for k, v in preset.items():
            if getattr(a, k, None) is None:
                setattr(a, k, v)
    apply_lambda(p, a, align_given)
    check_teacher(p, a, ema_flags)
    check_arch(p, a, given)
    check_query_tokens(p, a, given, horizon_flags)
    # The rules of the values that are not observed (M.MISSING_RULES): those of Timestral for a new run of the
    # Timestral backbone. A --resume keeps the rules of its save (main).
    a.missing = "timestral" if a.arch == "timestral" else "zeros"
    if a.compile == "true" and a.arch != "timestral":
        p.error("--compile true needs --arch timestral")
    a.compile = a.arch == "timestral" if a.compile is None else a.compile == "true"
    if a.mix != "paper" and a.triplets:
        p.error("--triplets needs --mix paper")
    if a.mix != "timestral" and (a.composite_ratio or a.crossfade_ratio):
        p.error("--composite-ratio and --crossfade-ratio need --mix timestral")
    if a.mix == "real" and a.arma_ratio:
        p.error("--mix real has no synthetic row")
    if a.horizons < 1 or a.channels < 1:
        p.error("--horizons and --channels count from 1")
    if a.schedule == "linear" and a.warmup >= a.steps:
        p.error("--schedule linear needs --warmup less than --steps: the decay starts after the warmup")
    if a.loss == "values":
        given = ["--" + k.replace("_", "-") for k in LATENT_FLAGS if getattr(a, k) is not None]
        if given:
            p.error(f"--loss values reads no {', '.join(given)}")
    if a.tau is not None and a.tau <= 0:
        p.error("--tau is above 0")
    if a.loss == "contrastive" and a.rep_weight is not None:
        p.error("--rep-weight needs --loss align")
    if not set(a.negatives or ()) <= set(L.NEGATIVES):
        p.error(f"--negatives: a list of {','.join(L.NEGATIVES)}")
    if a.loss == "align" and a.rep_weight and not set(a.negatives) & set(L.H_FAMILIES):
        p.error("L_rep needs channels, times or series in --negatives")
    check_covariates(p, a)
    if a.loss == "values" and a.norm == "instance":
        p.error("--loss values reads the EWMA normalisation only")
    blocks = [int(s) // 1000 for s in a.save_at.split(",") if s]
    if len(set(blocks)) < len(blocks):
        p.error("--save-at: 2 steps in one block of 1,000 steps write one file")
    return a


def apply_lambda(p, a, align_given):
    """--lambda: the loss is lambda x (the SIGReg terms at their weights) + (1 - lambda) x L_align, with L_align at the
    weight 1 (pooled_terms and latent_objective)."""
    if a.sigreg_lambda is None:
        return
    if not 0 < a.sigreg_lambda < 1:
        p.error("--lambda: above 0 and below 1")
    if align_given:
        p.error("--lambda sets the weight of L_align: give no --align-weight")
    if a.loss != "align" or a.rep_weight or not a.query_tokens:
        p.error("--lambda needs --loss align, --rep-weight 0 and --query-tokens: its loss is L_align and SIGReg only")
    a.align_weight = 1.0


def stops_target_gradient(args):
    """True when L_align stops the gradient into its target: the EMA teacher, or --align-stop-gradient true."""
    return args.teacher == "ema" or args.align_stop_gradient == "true"


def check_teacher(p, a, ema_flags):
    """Stop on --teacher none with a flag of the EMA teacher (``ema_flags``: --ema-tau and --ema-schedule of the
    command), and with a term that reads a teacher key: --loss contrastive, --loss values and L_rep."""
    if a.teacher != "none":
        if a.teacher == "ema" and a.align_stop_gradient == "true":
            p.error("--align-stop-gradient true needs --teacher none: the EMA teacher already stops the gradient of "
                    "L_align into its target")
        return
    refused = ema_flags + ([f"--loss {a.loss}"] if a.loss != "align" else [])
    if a.loss == "align" and a.rep_weight:
        refused.append(f"L_rep (--rep-weight {a.rep_weight:g})")
    if refused:
        p.error(f"--teacher none refuses {', '.join(refused)}: it has no EMA teacher, and its loss is L_align and "
                "SIGReg. Give --loss align --rep-weight 0")


def check_arch(p, a, given):
    """Stop on a flag of the Timestral backbone with our backbone, and on a value out of the limits
    of the Timestral backbone. Then the flags of the blocks are bools."""
    if a.arch == "ours":
        given += [f"--{k.replace('_', '-')} timestral" for k in ("norm", "patch_embedding")
                  if getattr(a, k) == "timestral"]
        if given:
            p.error(f"{', '.join(given)} needs --arch timestral")
        if a.window != data.WINDOW:
            p.error(f"--window {a.window} needs --arch timestral: a save of our backbone does not hold its window, "
                    f"thus its head and its score read {data.WINDOW} values")
        return
    if a.loss == "values" or a.norm == "instance" or a.patch_embedding == "timesfm":
        p.error("--arch timestral reads no --loss values, --norm instance or --patch-embedding timesfm")
    if a.heads is None:
        if a.width % TB.HEAD_SIZE:
            p.error(f"--arch timestral: give --heads, or a width that is a multiple of {TB.HEAD_SIZE}")
        a.heads = a.width // TB.HEAD_SIZE
    if a.width % a.heads or (a.width // a.heads) % 4:
        p.error("--arch timestral: RoPE needs a head size (width / heads) that is a multiple of 4")
    a.qk_norm, a.attn_out_norm = (getattr(a, k) == "true" for k in ("qk_norm", "attn_out_norm"))
    check_mup(p, a, given)


def check_mup(p, a, given):
    """Set the muP rule of the Timestral backbone from --mup and --completep, which exclude each other, then stop on a
    base flag with no rule, and on a base out of its limits. The rules have the names of their flags."""
    a.mup, a.completep = a.mup == "true", a.completep == "true"
    if a.mup and a.completep:
        p.error("--mup true and --completep true exclude each other. --mup true: the width rules of muP and the depth "
                "rule of Depth-muP. --completep true: the width and depth rules of CompleteP")
    a.mup_rule = M.MUP_RULE if a.mup else M.COMPLETEP_RULE if a.completep else None
    base_flags = [f for f in given if f.startswith("--mup-")]
    if base_flags and not a.mup_rule:
        p.error(f"{', '.join(base_flags)} needs --mup true or --completep true")
    base = a.mup_base_width
    if a.mup_rule and (base < 1 or a.mup_base_layers < 1):
        p.error("--mup-base-width and --mup-base-layers count from 1")
    if a.mup_rule and (base % a.heads or (base // a.heads) % 4):
        p.error(f"--{a.mup_rule} true needs --heads that divides {base // 4}: the base model has the width {base} "
                "(--mup-base-width), and RoPE needs a head size that is a multiple of 4")


def check_covariates(p, a):
    """Stop on --covariates out of its limits, and on --rep-positive with no L_rep. Then --rep-positive has a
    value."""
    if a.rep_positive is not None and (a.loss != "align" or not a.rep_weight):
        p.error("--rep-positive needs --loss align and a weight of L_rep above 0 (--rep-weight)")
    a.rep_positive = a.rep_positive or "pair"
    if not a.covariates:
        return
    if a.arch != "timestral" or not a.query_tokens:
        p.error("--covariates needs --arch timestral --query-tokens: the rows of a series share their forecast "
                "blocks")
    if a.channels != 1:
        p.error("--covariates needs --channels 1: one row for each variate, the series ids on the batch axis")
    if not data.step_rows(a.batch_size, a.mix, a.arma_ratio, a.composite_ratio, a.crossfade_ratio, a.triplets)["real"]:
        p.error("--covariates needs real rows: the synthetic rows fill the batch. Each synthetic row is a univariate "
                "target, a series of its own, thus the flag changes no row, no loss term and no part of the model. A "
                "later stage on GiftEvalPretrain can add it")


def check_query_tokens(p, a, given, horizon_flags):
    """Stop on --forecast-block without --query-tokens, on a forecast block out of its limits, and on
    a flag of the horizons of our forecaster with --query-tokens (it has no horizon)."""
    if a.residual_variance is not None and a.residual_variance <= 0:
        p.error("--residual-variance: above 0")
    if not a.query_tokens:
        if "--forecast-block" in given:
            p.error("--forecast-block needs --query-tokens")
        if a.sigreg_residual:
            p.error("--sigreg-residual needs --query-tokens: a query token gives its forecast at the horizon 1")
        if a.sigreg_f_t or a.sigreg_f_batch:
            p.error("--sigreg-f-t and --sigreg-f-batch need --query-tokens: they read the query tokens")
        return
    if a.sigreg_residual and a.latent_sphere != "true":
        p.error("--sigreg-residual needs --latent-sphere true: r compares h and f on the sphere of the forecaster")
    if (a.sigreg_f_t or a.sigreg_f_batch) and a.latent_sphere != "true":
        p.error("--sigreg-f-t and --sigreg-f-batch need --latent-sphere true: they read f before the sphere")
    window = a.window // a.patch
    if not 1 <= a.forecast_block < window:
        p.error(f"--forecast-block: 1 to {window - 1} patches. A pass of the score reads {window} - K latents")
    if horizon_flags:
        p.error(f"--query-tokens has one pooled term and no horizon: it reads no {', '.join(horizon_flags)}. "
                "--forecast-block sets its blocks")


# ----------------------------------------------------------------------------- the step

def sign_flip(x):
    """Each series times +1 or -1. A NaN stays NaN: the value stays not observed."""
    B, _, C = x.shape
    signs = torch.where(torch.rand(B, 1, C, device=x.device) < 0.5,
                        torch.ones(1, device=x.device), -torch.ones(1, device=x.device))
    return x * signs


def mixup(x, freq_ids, seas_ids, model, p):
    """With the probability p, each row blends with a random partner row, and the label
    embeddings blend with the same weight. A value that is NaN in one of the 2 rows is NaN: the
    blend is observed where the 2 rows are observed (timestral-reproduction data.py, mix_values).
    With the rules before #518 (``model.missing`` "zeros"), the longer left padding of the 2 rows
    stays 0. Returns (x, the 2 blended embeddings, a function that makes them again), or Nones."""
    if p <= 0 or torch.rand(()).item() >= p:
        return x, None, None, None
    a = float(torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample())
    idx = torch.randperm(x.shape[0], device=x.device)
    x_mix = a * x + (1 - a) * x[idx]
    if model.missing == "zeros":
        x_mix = M.zero_union_padding(x_mix, x, x[idx])

    def embs():                                  # again on a new graph for each pass of a guard
        return [a * t(ids) + (1 - a) * t(ids[idx])
                for t, ids in ((model.freq_embedding, freq_ids), (model.seasonality_embedding, seas_ids))]
    return x_mix, *embs(), embs


def start_window_anchors(start_mask, P):
    """[B, T, C]: the patches whose next patch starts in the first window of the EWMA."""
    nxt = start_mask[:, P::P]
    return torch.cat([nxt, nxt.new_zeros(nxt.shape[0], 1, nxt.shape[2])], dim=1)


def instance_inputs(model, x):
    """Ablation row 4: each window draws the end of its context, from 1 patch to half of its
    real patches, and the mean and the standard deviation of the context normalise it. A window
    with less than 2 real patches has no target. Returns (x_norm, the context, the windows with
    no target)."""
    B, T_raw, _ = x.shape
    P, lengths = model.W, T_raw - M.leading_zero_count(x).cpu()
    u = torch.rand((B, 1, 1), dtype=torch.float64)
    n = lengths // P
    ends = (T_raw // P - n + 1 + (u * (n // 2).clamp(min=1)).long()) * P
    ends = torch.where(lengths < 2 * P, T_raw, ends).to(x.device)
    target = torch.arange(T_raw, device=x.device).view(1, -1, 1) >= ends
    return model.rev_norm(x, ends), ~target, ~target.any(dim=1, keepdim=True)


def horizon_sum(copies, args, total=None):
    """total + the copies of a term, one for each horizon j, at the weight 1, or 1/2^j under
    halving. The sums run in the order of the paper code."""
    for j, c in enumerate(copies):
        c = c * 0.5 ** j if args.horizon_weights == "halving" and j else c
        total = c if total is None else total + c
    return total


def latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args, series=None):
    """The loss of --loss align or contrastive, and its terms for the CSV. ``series``: the M.Series of the rows of
    --covariates, else None."""
    if args.norm == "instance":
        x_norm, start, no_target = instance_inputs(model, x)
    else:
        x_norm, start, no_target = model.rev_norm(x), model.rev_norm.start_mask, None
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    # The CPU draws the forecast blocks from the first real patches: their copy starts here, before the forward.
    first = M.HostCopy(M.first_patches(rows_of(zero_pad), series)) if model.query_tokens else None
    xr = model.inputs(x_norm, freq_ids, seas_ids, freq_embs, seas_embs, pad=model.rev_norm.pad_mask)
    f, h, e = model(xr, zero_pad) if series is None else model(xr, zero_pad, series)
    if args.teacher == "none":      # each term reads the student h of this forward (stops_target_gradient)
        teacher = h
    else:
        teacher = model.teacher(xr, zero_pad) if series is None else model.teacher(xr, zero_pad, series)
    pad = zero_pad | start_window_anchors(start, model.W)
    if no_target is not None:
        pad = pad | no_target.expand(-1, pad.shape[1], -1)
    f_terms = args.sigreg_f_t or args.sigreg_f_batch
    lam = 1.0 if args.sigreg_lambda is None else args.sigreg_lambda
    if model.query_tokens and f_terms:
        f_before_sphere, no_forecast = query_forecasts(model, h, zero_pad, first, series, on_sphere=False)
        terms, total = pooled_terms(model.sphere(f_before_sphere), no_forecast, h, teacher, pad, args)
    elif model.query_tokens:
        terms, total = pooled_terms(*query_forecasts(model, h, zero_pad, first, series), h, teacher, pad, args)
    else:
        terms, total = horizon_terms(horizon_forecasts(model, f, h, zero_pad, args.horizons), h, teacher, pad, args)
    if args.sigreg_e:
        terms["sigreg_e"] = L.sigreg(e, pad)
        total = total + lam * args.sigreg_e * terms["sigreg_e"]
    # One draw of the projections for the terms on h, at the place of the draw of SIGReg on h. With no term, no draw.
    a = L.projections(h) if args.sigreg_h or args.sigreg_t or args.sigreg_batch or args.sigreg_residual or f_terms \
        else None
    for name, weight, term in (("sigreg_h", args.sigreg_h, L.sigreg), ("sigreg_t", args.sigreg_t, L.sigreg_time),
                               ("sigreg_batch", args.sigreg_batch, L.sigreg_batch)):
        if weight:
            terms[name] = term(h, pad, a=a)
            total = total + lam * weight * terms[name]
    if args.sigreg_residual:
        r, r_pad = forecast_residual(model, h, zero_pad, pad, first, series, args.residual_before_sphere == "true")
        terms["sigreg_residual"] = L.sigreg_batch(r, r_pad, a=a, variance=args.residual_variance)
        total = total + lam * args.sigreg_residual * terms["sigreg_residual"]
    for name, weight, term in (("sigreg_f_t", args.sigreg_f_t, L.sigreg_time),
                               ("sigreg_f_batch", args.sigreg_f_batch, L.sigreg_batch)):
        if weight:
            terms[name] = term(f_before_sphere, pad | no_forecast, a=a)
            total = total + lam * weight * terms[name]
    return total, terms, pad


def forecast_residual(model, h, zero_pad, pad, first=None, series=None, before_sphere=False):
    """(r, its padding), each over the anchors t of L_align: r = sphere(h_{t+1}) - f_t, with f_t the forecast of the
    latent of the patch t + 1 at the horizon 1 (query_forecasts with blocks of 1 patch) and no gradient. Thus only the
    encoder gets the gradient of r. The forecaster reads h on the sphere and gives f on it (model.sphere): thus r does
    not change with the scale of h. ``before_sphere``: r = h_{t+1} - f_t, with h and f before the sphere (f after
    the RMSNorm of the forecaster). The padding: that of L_align, pad and no forecast."""
    with torch.no_grad():
        f, no_forecast = query_forecasts(model, h, zero_pad, first, series, horizon_1=True, on_sphere=not before_sphere)
    target = h[:, 1:] if before_sphere else model.sphere(h[:, 1:])
    return target - f[:, :-1], (pad | no_forecast)[:, :-1]


def horizon_terms(forecasts, h, teacher, pad, args):
    """(terms, total) of our forecaster: the terms of each horizon j, with the forecasts of
    horizon_forecasts."""
    terms, total = {}, h.new_zeros(())
    if args.loss == "contrastive":
        copies = L.contrastive_losses(forecasts[0], h, teacher, forecasts[1:], pad, args.tau, args.negatives,
                                      rep_pair=args.representation_pair == "true",
                                      matched=args.forecast_negatives == "matched")
        terms = {f"l_joint_d{j}": c for j, c in enumerate(copies)}
        total = horizon_sum(copies, args)
    elif args.rep_weight:
        terms["l_rep"] = L.rep_loss(h, teacher, pad, args.tau, args.negatives, args.rep_positive)
        total = args.rep_weight * terms["l_rep"]
    if args.align_weight:
        copies = []
        for j, f_j in enumerate(forecasts):
            T = f_j.shape[1] - j
            la = L.align_loss(f_j if j == 0 else f_j[:, :T], teacher[:, j:], pad[:, :T],
                              stop_gradient=stops_target_gradient(args))
            terms[f"l_align_d{j}"] = la
            copies.append(args.align_weight * la)
        # The paper code adds the copies of L_align one by one to L_rep, but as one sum to the joint
        # loss. Each order of the sums keeps the bits of its runs.
        if args.loss == "align":
            total = horizon_sum(copies, args, total)
        else:
            total = total + horizon_sum(copies, args)
    return terms, total


def horizon_forecasts(model, f, h, zero_pad, horizons):
    """One [B, T, C, H] tensor for each horizon j: at patch t, the forecast of the latent of patch
    t + 1 + j from the patches up to t. f, then the rolled copies of the forecaster."""
    B, T, C, _ = h.shape
    valid = TB.key_validity(zero_pad.permute(0, 2, 1).reshape(B * C, T))
    return [f] + model.rollout(f, M.window_latent_norm(h, zero_pad), horizons - 1, valid)


def rows_of(pad):
    """[B, T, C] -> [B * C, T]: one row for each channel of each window."""
    return pad.transpose(1, 2).reshape(-1, pad.shape[1])


def query_forecasts(model, h, zero_pad, first=None, series=None, horizon_1=False, on_sphere=True):
    """(f, no_forecast): the query tokens in the layout of the forecast f of our forecaster. One pass
    of random forecast blocks (TimestralBackbone.tiled_queries) gives a query token to each patch
    after the first real patch. It forecasts the latent of its patch from the patches before its
    block. f [B, T, C, H] at patch t is the query token of patch t + 1: thus the losses pair it with
    the teacher latent of patch t + 1, as the forecast f_t of our forecaster. no_forecast [B, T, C]:
    the patches t with no query token at patch t + 1. ``first``: a HostCopy of M.first_patches
    (tiled_queries). ``series`` (--covariates, C = 1): the M.Series of the rows. Each
    patch of a past covariate row has no forecast: the released rule, the score reads no forecast
    of a covariate. ``horizon_1``: blocks of 1 patch (model.tiled_queries), thus f at patch t forecasts the latent
    of patch t + 1 from all the patches up to t. ``on_sphere`` False: q before the sphere of the forecaster."""
    B, T, C, H = h.shape
    q, _, active = model.tiled_queries(h.transpose(1, 2).reshape(B * C, T, H), rows_of(zero_pad), first, series,
                                       horizon_1, on_sphere)
    f = torch.cat([q[:, 1:], q.new_zeros(B * C, 1, H)], dim=1)
    no_forecast = torch.cat([~active[:, 1:], active.new_ones(B * C, 1)], dim=1)
    if series is not None:
        no_forecast = no_forecast | series.covariate()[:, None]
    unflat = lambda t: t.reshape(B, C, T, *t.shape[2:]).transpose(1, 2)
    return unflat(f), unflat(no_forecast)


def pooled_terms(f, no_forecast, h, teacher, pad, args):
    """(terms, total) of the query tokens (query_forecasts): one term of each loss over all the
    query tokens, each token at the weight 1. The contrastive term has the weight --contrastive-weight
    (POOLED_WEIGHT by default), and L_align has POOLED_WEIGHT times --align-weight: POOLED_WEIGHT is
    the count of the horizons of our forecaster. With --lambda, L_align has 1 - lambda times
    --align-weight (1). For the CSV only, the terms also hold the parts of the
    contrastive fraction: l_joint = l_floor + gap_forecast + gap_latent + gap_negatives, and the 2 sides
    of the negatives: l_floor + gap_negatives = negatives_f + negatives_h, K = k_f + k_h."""
    terms, total = {}, h.new_zeros(())
    if args.loss == "contrastive":
        rep_pair = args.representation_pair == "true"
        copies, floor = L.contrastive_losses(f, h, teacher, [], pad, args.tau, args.negatives, no_forecast, rep_pair,
                                             return_floor=True, matched=args.forecast_negatives == "matched")
        terms["l_joint"] = copies[0]
        total = args.contrastive_weight * terms["l_joint"]
        terms.update(L.positive_parts(f, h, teacher, pad, args.tau, no_forecast, rep_pair))   # the CSV only
        terms.update(floor)                                                                  # the CSV only
    elif args.rep_weight:
        terms["l_rep"] = L.rep_loss(h, teacher, pad, args.tau, args.negatives, args.rep_positive)
        total = args.rep_weight * terms["l_rep"]
    if args.align_weight:
        terms["l_align"] = L.align_loss(f, teacher, pad | no_forecast, stop_gradient=stops_target_gradient(args))
        share = POOLED_WEIGHT if args.sigreg_lambda is None else 1 - args.sigreg_lambda
        total = total + share * args.align_weight * terms["l_align"]
    return terms, total


def clean_rows(pad):
    """The count of the rows with no padded patch, on the device of pad."""
    return (~pad.reshape(pad.shape[0], -1).any(dim=1)).sum()


def paper_draw(pad, clean=None):
    """The paper runs logged a diagnostic after each step that drew a permutation of the rows
    with no padded patch, on the device. Keep the draw: the masks of each later step stay those
    of the paper runs. ``clean``: the count of these rows (clean_rows), else this function reads it
    from the device."""
    clean = int(clean_rows(pad)) if clean is None else clean
    n = clean if clean >= 2 else pad.shape[0]
    if n > 1:
        torch.randperm(n, device=pad.device)


def host_values(loss, terms, pad):
    """(the loss, {term: value}, the count of clean_rows) on the CPU, from one copy: the only wait of the step for
    the GPU. The values are those of .item()."""
    names = [k for k, v in terms.items() if torch.is_tensor(v)]
    parts = [loss.detach()] + [terms[k].detach() for k in names] + [clean_rows(pad)]
    values = torch.stack([v.double().reshape(()) for v in parts]).tolist()
    return values[0], {**terms, **dict(zip(names, values[1:-1]))}, int(values[-1])


# ----------------------------------------------------------------------------- the value objective

def draw_patch_sizes(freq_ids):
    """One patch size for each row: uniform over the sizes of its frequency class."""
    ids = freq_ids.detach().cpu().long()
    out = torch.empty(len(ids), dtype=torch.long)
    for i in ids.unique().tolist():
        rows = (ids == i).nonzero().squeeze(1)
        choices = torch.tensor(M.train_sizes(data.FREQ_NAMES[i]))
        out[rows] = choices[torch.randint(len(choices), (len(rows),))]
    return out


def value_group(model, x, pad, keep, P, depth, labels):
    """The pinball loss of the rows of patch size P at each depth. Depth j reads the median
    forecast of depth j - 1, and predicts the patch j further. The padding stays 0."""
    B, T_raw, C = x.shape
    T, x_in, depths = T_raw // P, x, []
    patches = lambda t, j: t.view(B, T, P, C).permute(0, 1, 3, 2)[:, 1 + j:]
    for j in range(depth + 1):
        f, _, _ = model(model.inputs(x_in, *labels, patch=P))
        v_hat = model.value_heads[str(P)](f.float()).reshape(B, T, C, len(L.QUANTILES), P)
        n = T - 1 - j
        depths.append(L.pinball(v_hat[:, :n], patches(x, j), patches(keep, j)))
        if j < depth:
            x_in = v_hat[:, :, :, len(L.QUANTILES) // 2].permute(0, 1, 3, 2).reshape(B, T * P, C)
            shifted = torch.zeros_like(pad)
            shifted[:, :T_raw - (j + 1) * P] = pad[:, (j + 1) * P:]
            x_in = x_in.masked_fill(shifted, 0.0)
    loss = depths[0]
    for d in depths[1:]:
        loss = loss + d
    return loss, depths


def value_objective(model, inp, depth, active=None):
    """The Moirai-style loss and its depths. The rows of each patch size train as one group,
    with the weight of their count. ``active``: the other rows read zeros and count for nothing
    (a pass of a guard)."""
    x, pad, sizes = inp["x_norm"], inp["pad"], inp["sizes"]
    embs = (inp["freq_embs"], inp["seas_embs"])
    keep = ~pad
    if active is not None:
        x = x.masked_fill(~active.view(-1, 1, 1), 0.0)
        if inp["mix"] is not None:
            embs = inp["mix"]()
        keep = ~pad & active.view(-1, 1, 1).expand_as(x)
    n = x.shape[0] if active is None else int(active.sum())
    loss, per_depth = 0.0, [0.0] * (depth + 1)
    for P in sizes.unique().tolist():
        rows = (sizes == P).nonzero().squeeze(1)
        take = lambda t: None if t is None else t[rows.to(t.device)]
        labels = (take(inp["freq_ids"]), take(inp["seas_ids"]), take(embs[0]), take(embs[1]))
        g_loss, g_depths = value_group(model, take(x), take(pad), take(keep), P, depth, labels)
        share = (len(rows) if active is None else int(active[rows.to(active.device)].sum())) / n
        loss = loss + share * g_loss
        per_depth = [a + share * b for a, b in zip(per_depth, g_depths)]
    return loss, per_depth


# ----------------------------------------------------------------------------- the guards of the values

class SpikeGuard:
    """A step is a spike when its gradient norm is above 10 times the median of the last 200
    clean steps (the clip norm 1 before 50 of them). A pass with n of the B rows has a noisier
    gradient, so its limit grows with sqrt(B / n). A save keeps the history."""

    def __init__(self, factor=10.0, prior=1.0):
        self.factor, self.prior, self.norms = factor, prior, []

    def threshold(self, n, B):
        ref = self.prior if len(self.norms) < 50 else sorted(self.norms)[len(self.norms) // 2]
        return self.factor * ref * math.sqrt(B / n)

    def record(self, norm):
        if math.isfinite(norm):
            self.norms = (self.norms + [norm])[-200:]


def grad_norm(model):
    norms = [torch.linalg.vector_norm(p.grad.detach()) for p in model.parameters() if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0


def finite_step(loss_val, model):
    flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    return math.isfinite(loss_val) and (bool(torch.stack(flags).all()) if flags else True)


def find_culprits(is_bad, rows, ranked, outliers):
    """The rows to drop so that the pass with the other rows is clean. A bisection: each bad
    half is split again down to single rows. It first tries the pass without the outliers of
    the input gradient, then without the top 1, 2, 4 ... 64 rows of its norm. Returns
    (culprits, clean): clean is False only when every row is bad."""
    def search(part, context):
        if len(part) == 1:
            return list(part)
        first, second = part[:len(part) // 2], part[len(part) // 2:]
        first_bad, second_bad = is_bad(context + first), is_bad(context + second)
        if not (first_bad or second_bad):
            return search(second, context + first)
        return ((search(first, context) if first_bad else [])
                + (search(second, context) if second_bad else []))

    kept, culprits = list(rows), []
    part, context = kept, []
    outliers = [r for r in outliers if r in set(rows)]
    if outliers and len(outliers) < len(kept):
        rest = [r for r in kept if r not in set(outliers)]
        if not is_bad(rest):
            if len(outliers) == 1:
                return outliers, True
            part, context, ranked = outliers, rest, ()
    ranked, k = [r for r in ranked if r in set(rows)], 1
    while k <= min(64, len(ranked), len(kept) - 1):
        rest = [r for r in kept if r not in set(ranked[:k])]
        if not is_bad(rest):
            if k == 1:
                return ranked[:1], True
            part, context = ranked[:k], rest
            break
        k *= 2
    while True:
        found = search(part, context)
        culprits += found
        kept = [r for r in kept if r not in set(found)]
        if not kept:
            return culprits, False
        if not is_bad(kept):
            return culprits, True
        part, context = kept, []


def drop_bad_rows(model, inp, depth, rng, bad):
    """The step without the rows that make it bad. Each pass restores the random state of the
    step, so each row draws the same masks. Returns (culprits, the last pass or None)."""
    B, device = inp["x_norm"].shape[0], inp["x_norm"].device
    norms = torch.nan_to_num(torch.linalg.vector_norm(inp["x_norm"].grad.detach().flatten(1).double(), dim=1),
                             nan=float("inf"))
    ranked = norms.argsort(descending=True).tolist()
    outliers = (~(norms <= 100.0 * norms.median())).nonzero().view(-1).tolist()
    inp, last = dict(inp, x_norm=inp["x_norm"].detach()), {}

    def is_bad(rows):
        active = torch.zeros(B, dtype=torch.bool, device=device)
        active[list(rows)] = True
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state(rng[1], device)
        last["out"] = value_objective(model, inp, depth, active)
        last["out"][0].backward()
        return bad(last["out"][0].item(), len(rows))

    culprits, clean = find_culprits(is_bad, range(B), ranked, outliers)
    if not clean:
        model.zero_grad(set_to_none=True)
    return culprits, last["out"] if clean else None


def value_step(model, x, freq_ids, seas_ids, freq_embs, seas_embs, mix, args, guard):
    """The forward and the backward of --loss values, with the guards: a step with a NaN, then a
    step whose gradient norm is a spike, drops only the rows that cause it. Returns (loss, the
    terms for the CSV, skipped, the padding of the paper draw)."""
    x_norm = model.rev_norm(x)
    sizes = draw_patch_sizes(freq_ids)
    inp = dict(x_norm=x_norm.detach().requires_grad_(True), pad=model.rev_norm.pad_mask, sizes=sizes,
               freq_ids=freq_ids, seas_ids=seas_ids, freq_embs=freq_embs, seas_embs=seas_embs, mix=mix)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state(x.device) if x.is_cuda else None)
    loss, per_depth = value_objective(model, inp, args.horizons - 1)
    loss.backward()
    B, dropped, skipped, norm = x.shape[0], {"nan_dropped": 0, "spike_dropped": 0}, False, None
    if not finite_step(loss.item(), model):
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise SystemExit("the weights are not finite: no row to drop can help")
        culprits, out = drop_bad_rows(model, inp, args.horizons - 1, rng,
                                      lambda v, n: not finite_step(v, model))
        dropped["nan_dropped"], skipped = (-1, True) if out is None else (len(culprits), False)
        loss, per_depth = out or (loss, per_depth)
    if not skipped:
        norm = grad_norm(model)
        if not math.isfinite(norm) or norm > guard.threshold(B, B):
            culprits, out = drop_bad_rows(model, inp, args.horizons - 1, rng, lambda v, n: (
                not finite_step(v, model) or grad_norm(model) > guard.threshold(n, B)))
            dropped["spike_dropped"], skipped = (-1, True) if out is None else (len(culprits), False)
            loss, per_depth = out or (loss, per_depth)
            norm = None if out is None else grad_norm(model)
        if norm is not None:
            guard.record(norm)
    if dropped["nan_dropped"] or dropped["spike_dropped"]:
        print(f"  rows dropped: {dropped}", flush=True)
    terms = {f"val_err_d{j}": d for j, d in enumerate(per_depth)}
    # The draw of the paper diagnostic reads the rows of patch size 16, else of the largest group.
    found, counts = sizes.unique(return_counts=True)
    size = 16 if bool((found == 16).any()) else int(found[counts.argmax()])
    pad = M.patch_padding(model.rev_norm.pad_mask[(sizes == size).nonzero().squeeze(1).to(x.device)], size)
    return loss, {**terms, **dropped, "grad_norm": norm}, skipped, pad


# ----------------------------------------------------------------------------- the run

def lr_at(step, args):
    """A linear warmup, then a constant rate, or a decay to 0 at the last step: a cosine, or a straight line (linear:
    D2Z of Bergsma and others, ICLR 2025, arXiv 2502.15938)."""
    if step < args.warmup:
        return args.lr * step / args.warmup
    if args.schedule == "constant":
        return args.lr
    span = max(args.steps - args.warmup, 1)
    t = min(max(step - args.warmup, 0), span)
    if args.schedule == "linear":
        return args.lr * (span - t) / span
    return 0.5 * args.lr * (1.0 + math.cos(math.pi * t / span))


def ema_tau_at(step, args):
    """The EMA momentum: a linear ramp from --ema-tau to 1 over the run, or --ema-tau at each step with
    --ema-schedule constant. 0 stays 0."""
    if args.ema_tau == 0:
        return 0.0
    if args.ema_schedule == "constant":
        return float(args.ema_tau)
    frac = min(max(step / args.steps, 0.0), 1.0)
    return float(args.ema_tau) + frac * (EMA_TAU_END - float(args.ema_tau))


def mup_arguments(args):
    """The keyword arguments of M.mup_setup: the flags --mup-base-width, --mup-base-layers, --mup-init-input and
    --mup-init-output, with the defaults MUP, and the muP rule of the command."""
    return {**{k: getattr(args, f"mup_{k}") for k in MUP}, "rule": args.mup_rule}


def build(args, device):
    """The model and its AdamW. muP sets the init, and the rate, the weight decay and the AdamW epsilon of each
    parameter group."""
    config = dict(width=args.width, heads=args.heads, encoder_layers=args.encoder_layers,
                  forecaster_layers=args.forecaster_layers, patch_embedding=args.patch_embedding,
                  dropout=args.dropout, dropkey=args.dropkey, conv=args.conv_kernel,
                  dtype=args.precision, sphere=args.latent_sphere == "true", norm=args.norm)
    if args.loss == "values":
        config.update(patch_sizes=M.PATCH_SIZES, value_quantiles=len(L.QUANTILES))
    if args.arch == "timestral":
        config.update(arch="timestral", labels=args.time_scale_embedding == "learned",
                      query_tokens=args.query_tokens, block_size=args.forecast_block, qk_norm=args.qk_norm,
                      attn_out_norm=args.attn_out_norm, block_norm=args.block_norm, ffn=args.ffn,
                      patch=args.patch, window=args.window // args.patch,   # the patches of a training window
                      missing=args.missing, late_queries=args.late_queries)
    model = M.build_backbone(**config)
    mults = M.mup_setup(model, config, **mup_arguments(args)) if args.mup_rule else {}
    if args.teacher == "ema":
        model.make_teacher()
    model.to(device)
    if args.arch == "timestral" and args.kernels == "fused":
        model.fused = kernels.attention_available(device, args.width // args.heads, args.dropout)
    if args.compile and device.type == "cuda":
        M.compile_layers(model)
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("teacher_"):
            continue
        lr_m, wd_m, eps_m = mults.get(name, (1.0, 1.0, 1.0))
        group = groups.setdefault((lr_m, wd_m, eps_m), {"params": [], "lr": args.lr * lr_m,
                                                        "weight_decay": WEIGHT_DECAY * wd_m, "eps": EPS * eps_m})
        if mults:
            group["lr_mult"] = lr_m
        group["params"].append(p)
    opt = torch.optim.AdamW(list(groups.values()), lr=args.lr, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPS)
    if args.time_scale_embedding == "zero":                  # ablation row 5: no time scale
        with torch.no_grad():
            for table in (model.freq_embedding, model.seasonality_embedding):
                table.embedding.weight.zero_()
                table.embedding.weight.requires_grad_(False)
    return model, opt


def seed_position(rows, rows_done):
    """The position of the seeds of data.batches: the real windows that the run read before. A run with 0 real
    rows reads no window, thus the count of its synthetic rows gives the position, and a resumed run makes new
    rows. ``rows``: data.step_rows. ``rows_done``: [real windows, synthetic rows] of the steps before."""
    return rows_done[0] if rows["real"] else rows_done[1]


def run_name(save_dir, name):
    """A resumed run, or a run after a stop, writes new files: <name>_r2, then _r3, ..."""
    taken = lambda n: any(f.startswith(n + "_") and f.endswith((".pth", "_losses.csv"))
                          for f in os.listdir(save_dir))
    if not taken(name):
        return name
    k = 2
    while taken(f"{name}_r{k}"):
        k += 1
    return f"{name}_r{k}"


def generator_states(device):
    """The states of the generators of a run for its save: torch and numpy on the CPU, and the generator of the GPU
    (None for a run on the CPU). On a GPU, the sign flips, the mixup partners, the projections of SIGReg, DropKey and
    the dropout draw from the generator of the GPU."""
    return {"rng_state_torch": torch.get_rng_state(), "rng_state_numpy": np.random.get_state(),
            "rng_state_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_generators(state, device, reseed_gpu):
    """Set the generators of a --resume to their states in the save. The generator of the GPU stays at --seed with
    ``reseed_gpu``, and for a save with no such state: a save of the code before this state, or of a run on the CPU."""
    torch.set_rng_state(state["rng_state_torch"].cpu())
    np.random.set_state(state["rng_state_numpy"])
    if device.type == "cuda":
        gpu = None if reseed_gpu else state.get("rng_state_cuda")
        if gpu is not None:
            torch.cuda.set_rng_state(gpu.cpu(), device)
        print("the GPU generator " + ("starts again from --seed" if gpu is None else "continues from the save"))


def save(path, model, opt, step, rows, spike_norms, args):
    """The model, then its training state: the optimizer, the step, the RATE_FLAGS, the file of --init-from, the
    rows that the stream gave, the generators and the history of the spike guard. A resume reads both files."""
    torch.save(model.state_dict(), path)
    torch.save({"optimizer_state_dict": opt.state_dict(), "step": step, **{k: getattr(args, k) for k in RATE_FLAGS},
                "init_from": args.init_from, "hf_rows_consumed": rows[0], "synth_rows_consumed": rows[1],
                **generator_states(torch.device(args.device)), "spike_norms": spike_norms or None},
               path[:-4] + "_optimizer.pth")
    print(f"  -> saved {path}", flush=True)


def refuse(source, saved, given, changed, rule):
    """Stop the run: the save of ``source`` and the command have other values of the flags ``changed``."""
    text = lambda flags: " ".join(f"--{k} {flags.get(k, '(no record)')}" for k in changed)
    raise SystemExit(f"{source}: the save has {text(saved)}, and the command has {text(given)}. {rule}")


def check_resume(args, state):
    """Stop a --resume with another --init-from than its save records. The run scripts give the same flags at each
    start, thus the 2 are equal at a restart. Also stop a --resume that changes a linear decay: the save or the command
    has --schedule linear, and the 2 do not have the same RATE_FLAGS. A save of the code before linear has no record of
    these flags."""
    record = state.get("init_from")     # None: a run with no --init-from, or a save of the code before --init-from
    if args.init_from and args.init_from != record:
        refuse(f"--resume {args.resume}", {"init-from": record} if record else {}, {"init-from": args.init_from},
               ["init-from"], "To continue the run of the save, give its --init-from, or no --init-from. To start a "
                              "new run from the file, remove --resume")
    changed = [k for k in RATE_FLAGS if state.get(k) != getattr(args, k)]
    if not changed or "linear" not in (state.get("schedule"), args.schedule):
        return
    if "schedule" not in state:
        raise SystemExit(f"--resume {args.resume}: the save has no record of --schedule. Its run had constant or "
                         "cosine, thus its rates were not those of a linear decay: give the --schedule of its run, or "
                         "start a new run with --schedule linear")
    refuse(f"--resume {args.resume}", state, vars(args), changed,
           "With linear, these flags must not change in the middle of a run: give those of the save")


def mup_flags(arguments):
    """{flag: value} of the muP arguments of a save or of a command (M.mup_of, mup_arguments). None: no muP. The rule
    gives --mup and --completep: the rule of our backbone has neither flag."""
    if arguments is None:
        return {"mup": "false", "completep": "false"}
    rules = {"mup": M.MUP_RULE, "completep": M.COMPLETEP_RULE}
    return {**{flag: str(arguments["rule"] == rule).lower() for flag, rule in rules.items()},
            **{f"mup-{k.replace('_', '-')}": v for k, v in arguments.items() if k != "rule"}}


def check_resume_mup(args):
    """Stop a --resume with other muP flags than the arguments of muP in its save (M.mup_of): another rule, another
    base, or no muP. A save with no muP arguments (no muP, or a save of the code before them) resumes as before, but
    not with --completep true: that code had no CompleteP. A record with no rule (the code before the rules) is that of
    --mup true at the base depth. At another depth, M.mup_of stops the run."""
    saved = M.mup_of(torch.load(args.resume, map_location="cpu", mmap=True))
    if saved is None and args.mup_rule == M.COMPLETEP_RULE:
        refuse(f"--resume {args.resume}", {}, {"completep": "true"}, ["completep"],
               "A save with no muP record has no CompleteP: the code before the record had no CompleteP. Give the muP "
               "flags of its run")
    if saved is None:
        return
    record, given = mup_flags(saved), mup_flags(mup_arguments(args) if args.mup_rule else None)
    changed = [k for k in given if record[k] != given[k]]
    if changed:
        refuse(f"--resume {args.resume}", record, given, changed, "Give the muP flags of the save")


def resume_weights(state, model):
    """The state dict of a --resume for the model of the command: it takes the muP arguments of the command
    (M.record_mup). check_resume_mup checked them against those of the save, which can come from the code before the
    arguments or before the rules."""
    if not hasattr(model, M.MUP_RECORD):
        return state
    return {**state, M.MUP_RECORD: getattr(model, M.MUP_RECORD)}


def saved_missing(path):
    """The rules of the values that are not observed of the save ``path`` (M.MISSING_RULES): "zeros" for a save
    before #518 and for a save of our backbone. Thus a --resume keeps the rules of its run. The load maps the file
    (mmap): it reads the arch_config only."""
    return M.config_of(torch.load(path, map_location="cpu", mmap=True)).get("missing", "zeros")


def model_flags(state):
    """{flag: value} of the model of a state dict (M.config_of). A state dict of our backbone does not show --dropout
    and --dropkey."""
    flags = {"arch": "ours", "labels": bool(state["freq_embedding.embedding.weight"].any()),
             "mup": any(k.endswith("_scale") for k in state), **M.config_of(state)}
    flags["labels"] = "learned" if flags["labels"] else "zero"
    if "window" in flags:
        flags["window"] *= flags.get("patch", PATCH)   # M.config_of counts patches
    return {RENAMED_FLAGS.get(k, k).replace("_", "-"): str(v).lower() for k, v in flags.items()}


def init_weights(state, model):
    """The state dict of an --init-from save for the model of the command: all the weights of the save, and the
    arch_config and the muP arguments of the command. Thus the run and its saves have the --window, the
    --forecast-block and the muP flags of the command."""
    state = {k: v for k, v in state.items() if k != M.MUP_RECORD}
    if hasattr(model, M.MUP_RECORD):
        state[M.MUP_RECORD] = getattr(model, M.MUP_RECORD)
    return {**state, "arch_config": model.arch_config} if "arch_config" in state else state


def check_init(args):
    """Stop an --init-from on a save of another model, before the stream starts. Only the WINDOW_FLAGS can change. The
    CPU builds the model of the command for this check, and the random numbers of the run do not change."""
    state = torch.load(args.init_from, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model, _ = build(args, torch.device("cpu"))
    saved, given = model_flags(state), model_flags(model.state_dict())
    changed = [k for k in given if k in saved and saved[k] != given[k] and k not in WINDOW_FLAGS]
    if changed:
        refuse(f"--init-from {args.init_from}", saved, given, changed, "Give the model flags of the save")
    model.load_state_dict(init_weights(state, model))   # strict: another name or shape of a weight also stops the run


def main(argv=None):
    args = parse_args(argv)
    L.KERNELS = args.kernels
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    name = run_name(args.save_dir, args.run_name)
    state = (torch.load(args.resume[:-4] + "_optimizer.pth", map_location=device, weights_only=False)
             if args.resume else None)
    start, rows_done = 0, [0, 0]
    if state:
        check_resume(args, state)
        check_resume_mup(args)
        args.init_from = state.get("init_from")     # the next saves keep the record of the run
        start, rows_done = state["step"], [state["hf_rows_consumed"], state["synth_rows_consumed"]]
        args.missing = saved_missing(args.resume)
        args.late_queries = M.config_of(torch.load(args.resume, map_location="cpu", mmap=True)).get("late_queries")
    elif args.init_from:
        check_init(args)
    # The stream starts here: its first reads of the Hub overlap the build of the model.
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    rows = data.step_rows(args.batch_size, **shares)
    batches = data.batches(args.batch_size, **shares, seed=args.seed, position=seed_position(rows, rows_done),
                           index=args.data_index, root=args.data_root, channels=args.channels, window=args.window,
                           covariates=args.covariates, missing=args.missing)
    model, opt = build(args, device)
    if args.resume:
        model.load_state_dict(resume_weights(torch.load(args.resume, map_location=device), model))
    elif args.init_from:
        model.load_state_dict(init_weights(torch.load(args.init_from, map_location=device), model))
    if state:
        opt.load_state_dict(state["optimizer_state_dict"])
        print(f"resumed {args.resume} at step {start}")
        restore_generators(state, device, args.reseed_gpu)
    elif args.init_from:
        print(f"starts at step 0 from the weights of {args.init_from}")
    print(f"{name}: {sum(p.numel() for n, p in model.named_parameters() if not n.startswith('teacher_')):,} "
          f"parameters, {args.steps} steps of {rows['real']} real + {rows['arma']} forked ARMA + "
          f"{rows['composite']} composite + {rows['cross']} crossfade + {rows['triplet']} triplet "
          f"rows of {args.window} values, loss {args.loss}", flush=True)
    save_at = {int(s) for s in args.save_at.split(",") if s}
    guard, skipped_in_a_row = SpikeGuard(), 0
    guard.norms = (state or {}).get("spike_norms") or []
    log = open(os.path.join(args.save_dir, f"{name}_losses.csv"), "a", newline="")
    writer = None
    t_last, timing = time.time(), 0.0

    def stop(why):  # the state at the bad step: a resume reads other rows, so keep it
        log.close()
        save(os.path.join(args.save_dir, f"{name}_EMERGENCY_{step}.pth"), model, opt, step,
             rows_done, guard.norms, args)
        raise SystemExit(f"step {step}: {why}")

    for step in range(start + 1, args.steps + 1):
        t_step = time.perf_counter()
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        model.train()
        opt.zero_grad()
        batch = next(batches)
        x, freq_ids, seas_ids = (M.to_device(t, device) for t in batch[:3])
        series = M.Series(*batch[3:], device) if args.covariates else None
        if series is not None and step == start + 1:
            c = data.role_counts(batch[3][:rows["real"]], batch[4][:rows["real"]])
            print(f"first batch: {c['target']} target rows, {c['past_covariate']} past covariate rows, "
                  f"{c['padding']} padding rows of the {rows['real']} GiftEvalPretrain rows", flush=True)
        rows_done[0] += rows["real"] * args.channels          # the stream counts windows
        rows_done[1] += (rows["arma"] + rows["composite"]) * args.channels
        x = sign_flip(x)
        x, freq_embs, seas_embs, mix = mixup(x, freq_ids, seas_ids, model, args.mixup_p)
        ema_tau, skipped, clean = ema_tau_at(step, args) if args.teacher == "ema" else None, False, None
        if args.loss == "values":
            loss, terms, skipped, pad = value_step(model, x, freq_ids, seas_ids, freq_embs,
                                                   seas_embs, mix, args, guard)
            loss_val = loss.item()
            skipped_in_a_row = skipped_in_a_row + 1 if skipped else 0
            if skipped_in_a_row == 10:
                stop("10 steps in a row with each row bad")
            if args.grad_clip and not skipped:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        else:
            loss, terms, pad = latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args, series)
            loss.backward()   # the backward changes no weight: a bad loss stops the run with the weights before it
            loss_val, terms, clean = host_values(loss, terms, pad)
            if not math.isfinite(loss_val):
                stop(f"the loss is {loss_val}")
        if not skipped:
            opt.step()
        if args.teacher == "ema":
            model.update_teacher(ema_tau)
        paper_draw(pad, clean)
        timing += time.perf_counter() - t_step
        row = {"step": step, "loss": loss_val, "hf_rows_consumed": rows_done[0],
               "synth_rows_consumed": rows_done[1], "mixup_applied": int(mix is not None)}
        if args.teacher == "ema":
            row["ema_tau"] = ema_tau
        if args.loss == "align":
            row["rep_w"] = args.rep_weight
        row.update({k: v.item() if torch.is_tensor(v) else v for k, v in terms.items()})
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        if step % args.log_every == 0:
            n = min(args.log_every, step - start)
            sps = n / (time.time() - t_last)
            print(f"[{step:>7d}] loss={loss_val:.4f}  lr={lr:.3g}  {sps:.2f} steps/s  "
                  f"step={timing / n * 1000:.0f}ms  ETA {(args.steps - step) / sps / 3600:.1f}h", flush=True)
            t_last, timing = time.time(), 0.0
            log.flush()
        if step % args.save_every == 0 or step in save_at:
            save(os.path.join(args.save_dir, f"{name}_{step // 1000}k.pth"), model, opt, step,
                 rows_done, guard.norms, args)
    log.close()
    save(os.path.join(args.save_dir, f"{name}_final.pth"), model, opt, args.steps, rows_done, guard.norms, args)


if __name__ == "__main__":
    main()
