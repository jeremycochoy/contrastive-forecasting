"""Train a forecast head on a frozen backbone of the paper.

    python3 train_head.py --backbone X.pth                   # the attention head of the paper
    python3 train_head.py --backbone X.pth --head resblock   # the head without attention (Appendix B)
    python3 train_head.py --backbone X.pth --head linear     # one linear layer (PR #487)

The head reads latents of the frozen backbone. At each patch t, it gives 9 quantiles of the 16
values of patch t + 1. A step reads 256 windows of GiftEvalPretrain (the real rows of the
stream of the backbone) and takes one AdamW step on the pinball loss. A padded value is in no
term. TF32 is on, as in the paper runs. A resumed run (--resume) reads new windows, and draws new
dropout masks and new context ends, as the head trainer of the paper runs did. To score the head:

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
from train import run_name

Q, P = len(L.QUANTILES), 16   # 9 quantiles of the 16 values of a patch

# The recipe of each head, from the paper runs. The attention head reads the encoder latents
# of the window, then its forecast latents. The other heads read one forecast latent. The
# resblock head also trains on 3 rolled copies of the forecast (the forecaster applied again
# to its own output), on a frozen pass in fp16.
HEADS = {
    "attention": dict(lr=1e-3, warmup=0, schedule="constant", copies=0, pass_dtype="fp32"),
    "resblock": dict(lr=5e-4, warmup=1000, schedule="cosine", copies=3, pass_dtype="fp16"),
    "linear": dict(lr=1e-3, warmup=0, schedule="constant", copies=0, pass_dtype="fp32"),
}
COPY_SHARE = 0.25            # the weight of the rolled copies together in the loss (resblock)
FINAL_LR = 0.1               # the cosine ends at this share of the rate
BETAS, WEIGHT_DECAY, EPS = (0.9, 0.999), 0.01, 1e-8
GRAD_CLIP = 1.0
# The windows of one backbone pass of a head of one latent. The attention head passes its
# whole batch. The size of a pass can change the last bits of the latents, so both stay as
# in the paper runs.
PASS_ROWS = 128


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, help="a save of train.py")
    p.add_argument("--head", choices=HEADS, default="attention")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260722, help="the stream and the init of the head")
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-name", help="default: <backbone file name>_<head>. A name with files "
                                      "takes _r2, _r3 ... (a resume too)")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--resume", help="a numbered save; its _optimizer.pth must exist")
    p.add_argument("--data-root", help="a local copy of GiftEvalPretrain (tests)")
    p.add_argument("--data-index", help="the record-batch index of --data-root")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- the heads

class AttentionHead(nn.Module):
    """The attention head of the paper: 2 pre-norm transformer layers (8 heads, a feed-forward
    net of 4 times the width, dropout 0.1), a layer norm, and a linear map to 9 x 16 values.
    The module names are those of the paper heads, so each paper head loads."""

    def __init__(self, width, layers=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=4 * width, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        # The layers start as copies of one layer, as in the paper heads.
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.forecast_head = nn.Linear(width, Q * P)

    def forward(self, x, mask=None):
        """[N, T, H] -> [N, T, 9, 16]. ``mask`` [T, T] (True blocks), else a causal mask."""
        if mask is None:
            T = x.shape[1]
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            x = self.transformer(x, mask=mask, is_causal=True)
        else:
            x = self.transformer(x, mask=mask, is_causal=False)
        return self.forecast_head(self.norm(x)).unflatten(-1, (Q, P))


class LatentBlock(nn.Module):
    """x + W2 SiLU(W1 LayerNorm(x)): the feed-forward layer of a transformer."""

    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.hidden_layer = nn.Sequential(nn.Linear(width, hidden), nn.SiLU())
        self.output_layer = nn.Linear(hidden, width)

    def forward(self, x):
        return x + self.output_layer(self.hidden_layer(self.norm(x)))


class ResBlockHead(nn.Module):
    """The head without attention (Appendix B): 7 latent blocks, then the residual block of
    TimesFM in the other direction. One latent gives the 9 x 16 values of its next patch."""

    def __init__(self, width, hidden=1280, blocks=8):
        super().__init__()
        self.hidden_layer = nn.Sequential(nn.Linear(width, hidden), nn.SiLU())
        self.output_layer = nn.Linear(hidden, Q * P)
        self.residual_layer = nn.Linear(width, Q * P)
        self.norm = nn.LayerNorm(width)
        self.latent_blocks = nn.ModuleList(LatentBlock(width, hidden) for _ in range(blocks - 1))

    def forward(self, x):
        for block in self.latent_blocks:
            x = block(x)
        out = self.output_layer(self.hidden_layer(self.norm(x))) + self.residual_layer(x)
        return out.unflatten(-1, (Q, P))


class LinearHead(nn.Module):
    """One linear map from a latent to the 9 x 16 values of its next patch."""

    def __init__(self, width):
        super().__init__()
        self.forecast_head = nn.Linear(width, Q * P)

    def forward(self, x):
        return self.forecast_head(x).unflatten(-1, (Q, P))


def make_head(kind, width):
    return {"attention": AttentionHead, "resblock": ResBlockHead, "linear": LinearHead}[kind](width)


def load_head(path, width):
    """A saved head of this trainer or of the paper runs, in eval mode. Its keys give its kind
    and its sizes. The paper head of the instance normalisation (ablation row 4) is the head of
    patch size 16 in a bank: its keys start with "heads.16."."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("heads.16."): v for k, v in state.items()}
    count = lambda prefix, i: len({k.split(".")[i] for k in state if k.startswith(prefix)})
    if "residual_layer.weight" in state:
        head = ResBlockHead(width, state["hidden_layer.0.weight"].shape[0], 1 + count("latent_blocks.", 1))
    elif count("transformer.layers.", 2):
        head = AttentionHead(width, count("transformer.layers.", 2))
    else:
        head = LinearHead(width)
    head.load_state_dict(state)
    return head.eval()


# ----------------------------------------------------------------------------- the step

def context_ends(x):
    """The instance normalisation (ablation row 4): where the context of each window ends, a
    multiple of 16, as the paper heads drew it. The last max(1, round(r n)) of the n whole
    patches of real values are the target, r ~ U[0.15, 0.5]. A window with less than 2 whole
    patches has no target. The draw uses the CPU generator of torch."""
    T_raw = x.shape[1]
    lengths = (T_raw - M.leading_zero_count(x).cpu()).long()
    ratio = 0.15 + (0.5 - 0.15) * torch.rand((x.shape[0], 1, 1), dtype=torch.float64)
    target = torch.round(lengths // P * ratio).long().clamp(min=1)
    return torch.where(lengths < 2 * P, T_raw, (T_raw // P - target) * P).to(x.device)


def normalise(backbone, x):
    """(x_norm, the values that a target may count): the real values. Under the instance
    normalisation, only the real values after the end of the context: the context alone gives
    the mean and the standard deviation."""
    if isinstance(backbone.rev_norm, M.MeanStdNorm):
        ends = context_ends(x)
        x_norm = backbone.rev_norm(x, ends)
        t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
        return x_norm, ~backbone.rev_norm.pad_mask & (t >= ends)
    return backbone.rev_norm(x), ~backbone.rev_norm.pad_mask


@torch.no_grad()
def frozen_latents(backbone, x_norm, freq_ids, seas_ids, rows):
    """(f, h) [B, T, H]: the forecast and the encoder latents of the frozen backbone (one
    channel), in passes of ``rows`` windows."""
    passes = [backbone(backbone.inputs(x_norm[i:i + rows], freq_ids[i:i + rows], seas_ids[i:i + rows]))
              for i in range(0, len(x_norm), rows)]
    return torch.cat([f[:, :, 0] for f, _, _ in passes]), torch.cat([h[:, :, 0] for _, h, _ in passes])


def next_patches(values):
    """[B, T - 1, 16]: at each patch t of [B, T * 16, 1] windows, the values of patch t + 1.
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
    return L.pinball(preds[:, :targets.shape[1]], targets, keep)


def copy_loss(head, latents, targets, keep, j):
    """The loss of copy j of the forecast: at patch t, it decodes patch t + 1 + j."""
    n = targets.shape[1] - j
    return L.pinball(head(latents)[:, :n], targets[:, j:], keep[:, j:])


def lr_scale(step, recipe, steps):
    """The rate at step ``step`` (from 0), as a share of the rate of the recipe: a linear
    warmup, then constant, or a cosine down to FINAL_LR at the last step."""
    if step < recipe["warmup"]:
        return step / recipe["warmup"]
    if recipe["schedule"] == "constant":
        return 1.0
    if step >= steps:
        return FINAL_LR
    t = (step - recipe["warmup"]) / max(steps - recipe["warmup"], 1)
    return FINAL_LR + 0.5 * (1.0 - FINAL_LR) * (1.0 + math.cos(math.pi * t))


# ----------------------------------------------------------------------------- the run

def save(path, head, opt, step):
    """The head, then its optimizer state and its step. A resume reads both files."""
    torch.save(head.state_dict(), path)
    torch.save({"optimizer_state_dict": opt.state_dict(), "step": step}, path[:-4] + "_optimizer.pth")
    print(f"  -> saved {path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    recipe, depth = HEADS[args.head], HEADS[args.head]["copies"]
    torch.backends.cuda.matmul.allow_tf32 = True   # as the paper heads trained
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    backbone = M.load_backbone(args.backbone, device, recipe["pass_dtype"])
    if backbone.value_heads is not None:
        raise SystemExit("this backbone forecasts with its own value heads: "
                         "python3 score.py --backbone X.pth")
    if args.head != "attention" and isinstance(backbone.rev_norm, M.MeanStdNorm):
        raise SystemExit(f"--head {args.head} reads a backbone with the EWMA normaliser")
    if args.head != "attention":
        # The paper heads of one latent took the seed again after the backbone was built, so
        # their init does not depend on the backbone.
        torch.manual_seed(args.seed)
    head = make_head(args.head, backbone.width).to(device).train()
    opt = torch.optim.AdamW(head.parameters(), lr=recipe["lr"], betas=BETAS,
                            weight_decay=WEIGHT_DECAY, eps=EPS)
    start = 0
    if args.resume:
        head.load_state_dict(torch.load(args.resume, map_location=device))
        state = torch.load(args.resume[:-4] + "_optimizer.pth", map_location=device, weights_only=False)
        opt.load_state_dict(state["optimizer_state_dict"])
        start = state["step"]
        print(f"resumed {args.resume} at step {start}")
    rows = start * args.batch_size   # the windows that the stream gave, a resume reads new ones
    batches = data.prefetch(data.real_batches(args.batch_size, [args.seed, rows], args.data_index,
                                              args.data_root), 8)
    os.makedirs(args.save_dir, exist_ok=True)
    name = run_name(args.save_dir, args.run_name or f"{os.path.basename(args.backbone)[:-4]}_{args.head}")
    log = open(os.path.join(args.save_dir, f"{name}_losses.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "loss", "hf_rows_consumed"] + [f"loss_f{j}" for j in range(depth + 1) if depth])
    print(f"{name}: {args.head} head, {sum(p.numel() for p in head.parameters()):,} parameters, "
          f"{args.steps} steps of {args.batch_size} windows", flush=True)
    weights = [1 - COPY_SHARE] + [COPY_SHARE / depth] * depth if depth else [1.0]
    t_last, skips = time.time(), 0
    for step in range(start + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = recipe["lr"] * lr_scale(step - 1, recipe, args.steps)
        opt.zero_grad()
        x, freq_ids, seas_ids = (t.to(device) for t in next(batches))
        rows += args.batch_size
        with torch.no_grad():
            x_norm, keep = normalise(backbone, x)
            f, h = frozen_latents(backbone, x_norm, freq_ids, seas_ids,
                                  len(x) if args.head == "attention" else PASS_ROWS)
            targets, keep = next_patches(x_norm), next_patches(keep.float()) > 0.5
            copies = [f]
            if depth:   # each copy goes back in at the mean norm of h over the real patches
                scale = M.window_latent_norm(h.unsqueeze(2), M.patch_padding(backbone.rev_norm.pad_mask, P))
                copies += [c[:, :, 0] for c in backbone.rollout(f.unsqueeze(2), scale, depth)]
        # Each copy has its own backward pass, so one graph is in memory at a time.
        losses = []
        for j, weight in enumerate(weights):
            part = (attention_loss(head, f, h, targets, keep) if args.head == "attention"
                    else copy_loss(head, copies[j], targets, keep, j))
            (weight * part).backward()
            losses.append(part.detach())
        loss = sum(w * part for w, part in zip(weights, losses)).item()
        if not math.isfinite(loss):   # as the paper heads: no step, no row, no save for this batch
            skips += 1
            print(f"  [step {step}] NaN/Inf loss detected, skipping batch (total skips: {skips})", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
        opt.step()
        writer.writerow([step, loss, rows] + ([part.item() for part in losses] if depth else []))
        if step % args.log_every == 0:
            sps = min(args.log_every, step - start) / (time.time() - t_last)
            print(f"[{step:>6d}] loss={loss:.4f}  lr={opt.param_groups[0]['lr']:.3g}  {sps:.2f} steps/s  "
                  f"ETA {(args.steps - step) / sps / 3600:.1f}h", flush=True)
            t_last = time.time()
            log.flush()
        if step % args.save_every == 0:
            save(os.path.join(args.save_dir, f"{name}_{step // 1000}k.pth"), head, opt, step)
    log.close()
    save(os.path.join(args.save_dir, f"{name}_final.pth"), head, opt, args.steps)


if __name__ == "__main__":
    main()
