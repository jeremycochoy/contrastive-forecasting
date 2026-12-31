"""Train a forecast head on a frozen backbone of the paper.

    python3 train_head.py --backbone X.pth                    # the head without attention (Appendix B, #486)
    python3 train_head.py --backbone X.pth --head attention   # the attention head of the paper
    python3 train_head.py --backbone X.pth --head linear      # one linear layer (PR #487)

The head reads latents of the frozen backbone. At each patch t, it gives 9 quantiles of the 16
values of patch t + 1. A step reads 256 windows of GiftEvalPretrain (the real rows of the
stream of the backbone, of the window of the backbone: 1,024 values, or the --window of a
Timestral backbone) and takes one AdamW step on the pinball loss. A value that is not observed
is in no term: the rules of the backbone give these values (model.MISSING_RULES). A backbone with
the rules before #518 reads the rows of that code (data.legacy_rows). TF32 is on, as in the
paper runs. A resumed run (--resume) reads new windows, and draws new dropout masks and new
context ends, as the head trainer of the paper runs did.

The head of a Timestral backbone gives the 21 quantiles of Timestral, which cannot cross. With the
input block of Timestral, a target of patch t is in the frame of the statistics at the end of
patch t, the frame that the score inverts. With the query tokens, the head reads one pass of random
forecast blocks, as the backbone trained: each query token at the weight 1, and the target of each
block in the frame of the end of its context. To score the head:

    python3 score.py --backbone X.pth --head <save dir>/<run>_final.pth
"""
import argparse
import csv
import math
import os
import time

import torch
import torch.nn as nn

import data
import loss as L
import model as M
import timestral_blocks as TB
from train import run_name

Q, P = len(L.QUANTILES), 16   # 9 quantiles (21 for a Timestral backbone). P: the default patch, else backbone.W

# The recipe of each head, from the paper runs. The attention head reads the encoder latents
# of the window, then its forecast latents. The other heads read one forecast latent. The
# resblock head also trains on 3 rolled copies of the forecast (the forecaster applied again
# to its own output), on a frozen pass in fp16. --schedule can replace the schedule of a recipe.
HEADS = {
    "attention": dict(lr=1e-3, warmup=0, schedule="constant", copies=0, pass_dtype="fp32"),
    "resblock": dict(lr=5e-4, warmup=1000, schedule="cosine", copies=3, pass_dtype="fp16"),
    "linear": dict(lr=1e-3, warmup=0, schedule="constant", copies=0, pass_dtype="fp32"),
}
COPY_SHARE = 0.25            # the weight of the rolled copies together in the loss (resblock)
FINAL_LR = 0.1               # the cosine ends at this share of the rate
SCHEDULES = ("cosine", "linear", "constant")
BETAS, WEIGHT_DECAY, EPS = (0.9, 0.999), 0.01, 1e-8
GRAD_CLIP = 1.0
# The windows of one backbone pass of a head of one latent. The attention head passes its
# whole batch. The size of a pass can change the last bits of the latents, so both stay as
# in the paper runs.
PASS_ROWS = 128


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, help="a save of train.py")
    p.add_argument("--head", choices=HEADS, default="resblock")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--schedule", choices=SCHEDULES,
                   help="the rate after the warmup of the head (default: the schedule of its recipe, cosine for "
                        "resblock and constant for the others). cosine: down to FINAL_LR of the rate at step --steps. "
                        "linear (D2Z): a straight line down to 0 at step --steps. constant: the rate of the recipe")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260722, help="the stream and the init of the head")
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-name", help="default: <backbone file name>_<head>. A name with files "
                                      "takes _r2, _r3 ... (a resume too)")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--resume", help="a numbered save; its _optimizer.pth must exist")
    p.add_argument("--data-root", help="a local copy of GiftEvalPretrain that the stream reads in place of the Hub "
                                       "(README.md gives the download)")
    p.add_argument("--data-index", help="the record-batch index of --data-root")
    p.add_argument("--covariates", action="store_true",
                   help="a backbone of train.py --covariates: the stream of whole draws (data.real_draw_batches), "
                        "the rows of a series in one pass of the backbone with its masks, and the pinball loss of the "
                        "target rows only")
    p.add_argument("--compile", choices=("true", "false"), default="true",
                   help="on a GPU: torch.compile of the resblock or linear head and of the layers of a Timestral "
                        "backbone (true), with their numbers to the rounding of the pass. The first steps compile for "
                        "about 1 minute")
    a = p.parse_args(argv)
    warmup = HEADS[a.head]["warmup"]
    if a.schedule == "linear" and warmup >= a.steps:
        p.error(f"--schedule linear needs --steps more than the warmup of --head {a.head} ({warmup} steps)")
    a.schedule = a.schedule or HEADS[a.head]["schedule"]
    return a


# ----------------------------------------------------------------------------- the heads

class QuantileOutput(nn.Module):
    """The output of a head: the 9 quantile levels of the paper, or the 21 levels of Timestral,
    which cannot cross (TB.monotone_quantiles). A head with the levels of Timestral holds them
    in the buffer quantile_levels, so its save gives them."""

    def set_levels(self, levels, patch=P):
        self.levels, self.patch = tuple(levels), patch
        # Not in the save. A compiled head reads this tensor: a tensor that its pass makes stops the cache of the graph.
        self.register_buffer("quantile_gaps", torch.tensor(TB.quantile_gaps(self.levels), dtype=torch.float64),
                             persistent=False)
        if self.levels != L.QUANTILES:
            self.register_buffer("quantile_levels", torch.tensor(self.levels, dtype=torch.float64))

    def quantiles(self, out):
        """[..., Q * patch] -> [..., Q, patch]."""
        out = out.unflatten(-1, (len(self.levels), self.patch))
        if self.levels == L.QUANTILES:
            return out
        return TB.monotone_quantiles(out.transpose(-1, -2), self.levels, gaps=self.quantile_gaps).transpose(-1, -2)


class AttentionHead(QuantileOutput):
    """The attention head of the paper: 2 pre-norm transformer layers (8 heads, a feed-forward
    net of 4 times the width, dropout 0.1), a layer norm, and a linear map to 9 x patch values.
    The module names are those of the paper heads, so each paper head loads."""

    def __init__(self, width, layers=2, levels=L.QUANTILES, patch=P):
        super().__init__()
        self.set_levels(levels, patch)
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=4 * width, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        # The layers start as copies of one layer, as in the paper heads.
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.forecast_head = nn.Linear(width, len(levels) * patch)

    def forward(self, x, mask=None):
        """[N, T, H] -> [N, T, Q, patch]. ``mask`` [T, T] (True blocks), else a causal mask."""
        if mask is None:
            T = x.shape[1]
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            x = self.transformer(x, mask=mask, is_causal=True)
        else:
            x = self.transformer(x, mask=mask, is_causal=False)
        return self.quantiles(self.forecast_head(self.norm(x)))


class LatentBlock(nn.Module):
    """x + W2 SiLU(W1 LayerNorm(x)): the feed-forward layer of a transformer."""

    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.hidden_layer = nn.Sequential(nn.Linear(width, hidden), nn.SiLU())
        self.output_layer = nn.Linear(hidden, width)

    def forward(self, x):
        return x + self.output_layer(self.hidden_layer(self.norm(x)))


class ResBlockHead(QuantileOutput):
    """The head without attention (Appendix B): 7 latent blocks, then the residual block of
    TimesFM in the other direction. One latent gives the Q x patch values of its next patch."""

    def __init__(self, width, hidden=1280, blocks=8, levels=L.QUANTILES, patch=P):
        super().__init__()
        self.set_levels(levels, patch)
        self.hidden_layer = nn.Sequential(nn.Linear(width, hidden), nn.SiLU())
        self.output_layer = nn.Linear(hidden, len(levels) * patch)
        self.residual_layer = nn.Linear(width, len(levels) * patch)
        self.norm = nn.LayerNorm(width)
        self.latent_blocks = nn.ModuleList(LatentBlock(width, hidden) for _ in range(blocks - 1))

    def forward(self, x):
        for block in self.latent_blocks:
            x = block(x)
        return self.quantiles(self.output_layer(self.hidden_layer(self.norm(x))) + self.residual_layer(x))


class LinearHead(QuantileOutput):
    """One linear map from a latent to the Q x patch values of its next patch."""

    def __init__(self, width, levels=L.QUANTILES, patch=P):
        super().__init__()
        self.set_levels(levels, patch)
        self.forecast_head = nn.Linear(width, len(levels) * patch)

    def forward(self, x):
        return self.quantiles(self.forecast_head(x))


def make_head(kind, width, levels=L.QUANTILES, patch=P):
    return {"attention": AttentionHead, "resblock": ResBlockHead, "linear": LinearHead}[kind](
        width, levels=levels, patch=patch)


def head_levels(backbone):
    """The quantile levels of the heads of a backbone: those of Timestral for a Timestral backbone."""
    return TB.QUANTILES if backbone.arch == "timestral" else L.QUANTILES


def load_head(path, width):
    """A saved head of this trainer or of the paper runs, in eval mode. Its keys give its kind
    and its sizes. The paper head of the instance normalisation (ablation row 4) is the head of
    patch size 16 in a bank: its keys start with "heads.16."."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("heads.16."): v for k, v in state.items()}
    count = lambda prefix, i: len({k.split(".")[i] for k in state if k.startswith(prefix)})
    levels = tuple(state["quantile_levels"].tolist()) if "quantile_levels" in state else L.QUANTILES
    out = state["residual_layer.weight" if "residual_layer.weight" in state else "forecast_head.weight"]
    patch = out.shape[0] // len(levels)   # the output layer gives Q x patch values
    if "residual_layer.weight" in state:
        head = ResBlockHead(width, state["hidden_layer.0.weight"].shape[0], 1 + count("latent_blocks.", 1), levels,
                            patch)
    elif count("transformer.layers.", 2):
        head = AttentionHead(width, count("transformer.layers.", 2), levels, patch)
    else:
        head = LinearHead(width, levels, patch)
    head.load_state_dict(state)
    return head.eval()


# ----------------------------------------------------------------------------- the step

def context_ends(x, P):
    """The instance normalisation (ablation row 4): where the context of each window ends, a
    multiple of the patch P, as the paper heads drew it. The last max(1, round(r n)) of the n whole
    patches of real values are the target, r ~ U[0.15, 0.5]. A window with less than 2 whole
    patches has no target. The draw uses the CPU generator of torch."""
    T_raw = x.shape[1]
    lengths = (T_raw - M.leading_zero_count(x).cpu()).long()
    ratio = 0.15 + (0.5 - 0.15) * torch.rand((x.shape[0], 1, 1), dtype=torch.float64)
    target = torch.round(lengths // P * ratio).long().clamp(min=1)
    return torch.where(lengths < 2 * P, T_raw, (T_raw // P - target) * P).to(x.device)


def normalise(backbone, x):
    """(x_norm, the values that a target may count): the observed values. Under the instance
    normalisation, only the observed values after the end of the context: the context alone gives
    the mean and the standard deviation."""
    if isinstance(backbone.rev_norm, M.MeanStdNorm):
        ends = context_ends(x, backbone.W)
        x_norm = backbone.rev_norm(x, ends)
        t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
        return x_norm, ~backbone.rev_norm.pad_mask & (t >= ends)
    return backbone.rev_norm(x), ~backbone.rev_norm.pad_mask


@torch.no_grad()
def frozen_latents(backbone, x_norm, freq_ids, seas_ids, rows, pad_mask=None, series=None):
    """(f, h) [B, T, H]: the forecast and the encoder latents of the frozen backbone (one
    channel), in passes of ``rows`` windows. ``pad_mask`` [B, T_raw, 1]: the values that are not
    observed. f is None with the query tokens. ``series`` (--covariates): the M.Series of the rows,
    in one pass, so that the rows of a series read each other."""
    passes, rows = [], len(x_norm) if series is not None else rows
    for i in range(0, len(x_norm), rows):
        pad = None if pad_mask is None else pad_mask[i:i + rows]
        xr = backbone.inputs(x_norm[i:i + rows], freq_ids[i:i + rows], seas_ids[i:i + rows], pad=pad)
        patch_pad = None if pad is None else M.patch_padding(pad, backbone.W)
        passes.append(backbone(xr, patch_pad) if series is None else backbone(xr, patch_pad, series))
    h = torch.cat([h[:, :, 0] for _, h, _ in passes])
    return None if backbone.query_tokens else torch.cat([f[:, :, 0] for f, _, _ in passes]), h


@torch.no_grad()
def forecast_copies(backbone, f, h, pad, depth):
    """[c_0, .., c_depth], each [B, T, H]: c_j at patch t decodes patch t + 1 + j. The forecast f
    and its rolled copies: each copy goes back in at the mean norm of h over the real patches.
    ``pad`` [B, T, 1]: the patches with no observed value."""
    valid = TB.key_validity(pad[:, :, 0])
    copies = [f]
    if depth:
        scale = M.window_latent_norm(h.unsqueeze(2), pad)
        copies += [c[:, :, 0] for c in backbone.rollout(f.unsqueeze(2), scale, depth, valid)]
    return copies


@torch.no_grad()
def query_pass(backbone, h, pad, x, x_norm, keep, first=None, series=None):
    """([q], [(values, keep)]): one pass of random forecast blocks of the frozen backbone with the
    query tokens, as in its training (TimestralBackbone.tiled_queries). q [B, T, H]: the query token
    of each patch, which the head decodes into the values of its patch (query_targets). ``pad``
    [B, T, 1]: the patches with no observed value. ``first``: a HostCopy of M.first_patches.
    ``series`` (--covariates): the rows of a series share their blocks, and the loss reads the
    target rows only."""
    q, anchor, active = backbone.tiled_queries(h, pad[:, :, 0], first, series)
    values, kept = query_targets(backbone.rev_norm, x, x_norm, keep, anchor, active)
    if series is not None:
        kept = kept & ~series.covariate()[:, None, None]
    return [q], [(values, kept)]


def query_targets(norm, x, x_norm, keep, anchor, active):
    """(values, keep), each [B * C, T, patch]: at patch p, the values of patch p, and the values that
    the loss counts: the observed values of the patches in a forecast block (``anchor``, ``active``).
    With the input block of Timestral, the values are asinh((x - mean) / std), with the statistics
    at the end of the patch before the block of p: the frame of the end of the context of a B4
    pass, which score.py inverts. A target also needs an observed value of its row in this frame,
    as in Timestral (timestral-reproduction dhf.py, score_weights). Else the values are those of
    ``x_norm``, and ``keep`` [B, T_raw, C] gives the values that a target can count (normalise)."""
    (B, T_raw, C), P = x.shape, norm.patch_size
    rows = lambda t: t.permute(0, 2, 1).reshape(B * C, T_raw // P, P)
    if not isinstance(norm, M.CausalNorm):
        return rows(x_norm), rows(keep) & active[..., None]
    frame = (anchor - 1).clamp(min=0)
    mean, std = (rows(s)[:, :, -1].gather(1, frame)[..., None] for s in (norm.mean, norm.stdev))
    observed = rows(~norm.pad_mask)
    framed = observed.any(dim=2).cummax(dim=1).values.gather(1, frame)
    keep = observed & (active & framed)[..., None]
    values = (rows(x.float()) - mean) / std.clamp_min(torch.finfo(torch.float32).eps)
    return torch.where(keep, values.asinh(), torch.zeros_like(values)), keep


def copy_targets(norm, x, depth, x_norm=None, keep=None):
    """[(values, keep)] for j = 0 .. depth, each [B * C, T - 1 - j, patch]: at patch t, the values of
    patch t + 1 + j, and the values that the loss counts. ``keep`` [B, T_raw, C]: the values that
    a target can count (normalise). With the input block of Timestral, the values are in the frame
    of the statistics at the end of patch t, with the asinh (frame_targets). Else they are those
    of ``x_norm``."""
    if isinstance(norm, M.CausalNorm):
        return [frame_targets(norm, x, j) for j in range(depth + 1)]
    targets, keep = next_patches(x_norm, norm.patch_size), next_patches(keep.float(), norm.patch_size) > 0.5
    return [(targets[:, j:], keep[:, j:]) for j in range(depth + 1)]


def frame_targets(norm, x, j):
    """(values, keep), each [B * C, T - 1 - j, patch]: at patch t, asinh((x - mean) / std) of the
    observed values of patch t + 1 + j, with the statistics of the CausalNorm ``norm`` at the end of
    patch t. score.py inverts this frame at the end of the context. A target needs an observed value
    in patch t or before it: else its frame holds no value."""
    (B, T_raw, C), P = x.shape, norm.patch_size
    n = T_raw // P - 1 - j
    patches = lambda t: t.view(B, T_raw // P, P, C)
    real = patches(~norm.pad_mask)
    mean, std = (patches(s)[:, :n, -1:] for s in (norm.mean, norm.stdev))
    keep = real[:, 1 + j:] & real.any(dim=2, keepdim=True).cummax(dim=1).values[:, :n]
    values = (patches(x.float())[:, 1 + j:] - mean) / std.clamp_min(torch.finfo(torch.float32).eps)
    values = torch.where(keep, values.asinh(), torch.zeros_like(values))
    layout = lambda t: t.permute(0, 3, 1, 2).reshape(B * C, n, P)
    return layout(values), layout(keep)


def next_patches(values, P):
    """[B, T - 1, P]: at each patch t of [B, T * P, 1] windows, the values of patch t + 1.
    The stack and the permutation give the memory order of the paper code, so each sum of the
    loss adds its terms in the same order."""
    B, T_raw, C = values.shape
    patches = [values[:, (t + 1) * P:(t + 2) * P] for t in range(T_raw // P - 1)]
    return torch.stack(patches).permute(1, 3, 0, 2).reshape(B * C, -1, P)


def e_then_f_mask(T, device):
    """[2T, 2T], True blocks. The input is h_0 .. h_{T-1}, then f_0 .. f_{T-1}: the layout of
    the eval. f_t reads h_0 .. h_t and f_0 .. f_t, so it never reads h_{t+1}, the latent of
    its target patch."""
    i = torch.arange(2 * T, device=device)
    row, col = i.view(-1, 1), i.view(1, -1)
    return ~torch.where(row < T, col <= row, (col <= row - T) | ((col >= T) & (col <= row)))


def attention_loss(head, f, h, targets, keep):
    """The outputs at the positions of f are the forecasts."""
    T = f.shape[1]
    preds = head(torch.cat([h, f], dim=1), e_then_f_mask(T, f.device))[:, T:]
    return L.pinball(preds[:, :targets.shape[1]], targets, keep, head.levels)


def copy_loss(head, latents, targets, keep):
    """The loss of a copy of the forecast: at patch t, it decodes the targets of patch t
    (copy_targets). The head decodes only the latents with a target value that the loss reads:
    the other latents add 0 to the loss and to its gradient. Their count changes at each step,
    thus the CPU waits here for the GPU."""
    rows, patches = keep.any(dim=-1).nonzero(as_tuple=True)
    return L.pinball(head(latents[rows, patches]), targets[rows, patches], keep[rows, patches], head.levels)


def compile_head(head):
    """torch.compile of a resblock or linear head. copy_loss gives it another count of latents at
    each step, thus its shapes are dynamic."""
    head.compile(dynamic=True)
    return head


def head_recipe(args):
    """The recipe of --head, with the schedule of --schedule."""
    return {**HEADS[args.head], "schedule": args.schedule}


def lr_scale(step, recipe, steps):
    """The rate at step ``step`` (from 0), as a share of the rate of the recipe: a linear
    warmup, then constant, a cosine down to FINAL_LR at the last step, or a straight line down
    to 0 at the last step (linear: D2Z of Bergsma and others, ICLR 2025, arXiv 2502.15938)."""
    if step < recipe["warmup"]:
        return step / recipe["warmup"]
    if recipe["schedule"] == "constant":
        return 1.0
    if recipe["schedule"] == "linear":
        return max(steps - step, 0) / max(steps - recipe["warmup"], 1)
    if step >= steps:
        return FINAL_LR
    t = (step - recipe["warmup"]) / max(steps - recipe["warmup"], 1)
    return FINAL_LR + 0.5 * (1.0 - FINAL_LR) * (1.0 + math.cos(math.pi * t))


# ----------------------------------------------------------------------------- the run

# The flags of the rate of each step after the warmup of the head (lr_scale). Each save records them.
RATE_FLAGS = ("schedule", "steps")


def save(path, head, opt, step, args):
    """The head, then its optimizer state, its step, --schedule and --steps. A resume reads both files."""
    torch.save(head.state_dict(), path)
    torch.save({"optimizer_state_dict": opt.state_dict(), "step": step, **{k: getattr(args, k) for k in RATE_FLAGS}},
               path[:-4] + "_optimizer.pth")
    print(f"  -> saved {path}", flush=True)


def check_resume(args, state):
    """Stop a --resume with another --schedule or --steps than its save: the rates of the next steps would change. A
    save of the code before --schedule has no record of these flags, and it resumes as before."""
    changed = [k for k in RATE_FLAGS if k in state and state[k] != getattr(args, k)]
    if changed:
        text = lambda flags: " ".join(f"--{k} {flags[k]}" for k in changed)
        raise SystemExit(f"--resume {args.resume}: the save has {text(state)}, and the command has {text(vars(args))}. "
                         "Give the flags of the save, or start a new run with no --resume")


def main(argv=None):
    args = parse_args(argv)
    recipe = head_recipe(args)
    torch.backends.cuda.matmul.allow_tf32 = True   # as the paper heads trained
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda":
        # copy_loss gives the head another count of latents at each step. Segments that can grow keep the cache of
        # torch near the memory of a step: with fixed segments, it grew from 18 to 30 GB in 2,000 steps (RTX 5090).
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.manual_seed(args.seed)
    backbone = M.load_backbone(args.backbone, device, recipe["pass_dtype"])
    M.fuse_frozen(backbone, device)
    if backbone.value_heads is not None:
        raise SystemExit("this backbone forecasts with its own value heads: "
                         "python3 score.py --backbone X.pth")
    if args.head != "attention" and isinstance(backbone.rev_norm, M.MeanStdNorm):
        raise SystemExit(f"--head {args.head} reads a backbone with the EWMA normaliser")
    if args.head == "attention" and backbone.query_tokens:
        raise SystemExit("--head attention reads the forecasts of our forecaster: a backbone with query tokens "
                         "trains --head resblock or --head linear")
    if args.covariates and not (backbone.arch == "timestral" and backbone.query_tokens):
        raise SystemExit("--covariates needs a Timestral backbone with the query tokens (train.py --covariates)")
    depth = 0 if backbone.query_tokens else recipe["copies"]   # the query tokens: one term
    if args.head != "attention":
        # The paper heads of one latent took the seed again after the backbone was built, so
        # their init does not depend on the backbone.
        torch.manual_seed(args.seed)
    head = make_head(args.head, backbone.width, head_levels(backbone), backbone.W).to(device).train()
    if args.compile == "true" and device.type == "cuda":
        if args.head != "attention":   # the attention head of the paper stays as it trained
            compile_head(head)
        if backbone.arch == "timestral":
            M.compile_layers(backbone, frozen=True)
    opt = torch.optim.AdamW(head.parameters(), lr=recipe["lr"], betas=BETAS,
                            weight_decay=WEIGHT_DECAY, eps=EPS)
    start = 0
    if args.resume:
        head.load_state_dict(torch.load(args.resume, map_location=device))
        state = torch.load(args.resume[:-4] + "_optimizer.pth", map_location=device, weights_only=False)
        check_resume(args, state)
        opt.load_state_dict(state["optimizer_state_dict"])
        start = state["step"]
        print(f"resumed {args.resume} at step {start}")
    rows = start * args.batch_size   # the windows that the stream gave, a resume reads new ones
    stream = data.real_draw_batches if args.covariates else data.real_batches
    batches = data.prefetch(stream(args.batch_size, [args.seed, rows], args.data_index, args.data_root,
                                   window=backbone.window * backbone.W), 8)
    os.makedirs(args.save_dir, exist_ok=True)
    name = run_name(args.save_dir, args.run_name or f"{os.path.basename(args.backbone)[:-4]}_{args.head}")
    log = open(os.path.join(args.save_dir, f"{name}_losses.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "loss", "hf_rows_consumed"] + [f"loss_f{j}" for j in range(depth + 1) if depth])
    print(f"{name}: {args.head} head, {sum(p.numel() for p in head.parameters()):,} parameters, "
          f"{args.steps} steps of {args.batch_size} windows of {backbone.window * backbone.W} values, schedule {args.schedule}",
          flush=True)
    weights = [1 - COPY_SHARE] + [COPY_SHARE / depth] * depth if depth else [1.0]
    t_last, skips = time.time(), 0
    for step in range(start + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = recipe["lr"] * lr_scale(step - 1, recipe, args.steps)
        opt.zero_grad()
        batch = next(batches)
        x, freq_ids, seas_ids = (M.to_device(t, device) for t in batch[:3])
        if backbone.missing == "zeros":   # the rules before #518: the rows of that code, the same bits
            x = data.legacy_rows(x)
        series = M.Series(*batch[3:], device) if args.covariates else None
        rows += args.batch_size
        with torch.no_grad():
            x_norm, keep = normalise(backbone, x)
            pad_mask = backbone.rev_norm.pad_mask
            pad = M.patch_padding(pad_mask, backbone.W)
            # The CPU draws the forecast blocks from the first real patches: their copy starts before the pass.
            first = M.HostCopy(M.first_patches(pad[:, :, 0], series)) if backbone.query_tokens else None
            f, h = frozen_latents(backbone, x_norm, freq_ids, seas_ids,
                                  len(x) if args.head == "attention" else PASS_ROWS, pad_mask, series)
            if backbone.query_tokens:
                copies, targets = query_pass(backbone, h, pad, x, x_norm, keep, first, series)
            else:
                targets = copy_targets(backbone.rev_norm, x, depth, x_norm, keep)
                copies = forecast_copies(backbone, f, h, pad, depth)
        # Each copy has its own backward pass, so one graph is in memory at a time.
        losses = []
        for j, weight in enumerate(weights):
            part = (attention_loss(head, copies[0], h, *targets[0]) if args.head == "attention"
                    else copy_loss(head, copies[j], *targets[j]))
            (weight * part).backward()
            losses.append(part.detach())
        # One copy to the CPU: the step waits for the GPU here only.
        loss, *parts = torch.stack([sum(w * part for w, part in zip(weights, losses))] + losses).tolist()
        if not math.isfinite(loss):   # as the paper heads: no step, no row, no save for this batch
            skips += 1
            print(f"  [step {step}] NaN/Inf loss detected, skipping batch (total skips: {skips})", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
        opt.step()
        writer.writerow([step, loss, rows] + (parts if depth else []))
        if step % args.log_every == 0:
            sps = min(args.log_every, step - start) / (time.time() - t_last)
            print(f"[{step:>6d}] loss={loss:.4f}  lr={opt.param_groups[0]['lr']:.3g}  {sps:.2f} steps/s  "
                  f"ETA {(args.steps - step) / sps / 3600:.1f}h", flush=True)
            t_last = time.time()
            log.flush()
        if step % args.save_every == 0:
            save(os.path.join(args.save_dir, f"{name}_{step // 1000}k.pth"), head, opt, step, args)
    log.close()
    save(os.path.join(args.save_dir, f"{name}_final.pth"), head, opt, args.steps, args)


if __name__ == "__main__":
    main()
