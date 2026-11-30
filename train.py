"""Train a backbone of the paper.

    python3 train.py                          # the default: dark green on the Timestral mix
    python3 train.py --mix paper              # dark green, the model of the paper
    python3 train.py --loss contrastive       # the single contrastive loss, tau = 0.3
    python3 train.py --loss values            # the Moirai-style value-space baseline

Each step: a batch of real and synthetic windows, the forward of the student and of the EMA
teacher, the loss, one AdamW step, the EMA update. The losses CSV, the numbered saves and the
resume make a run of 166,000 steps on a rented box safe.
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch

import data
import loss as L
import model as M

# The data of a step. A flag on the command line wins over the value of the mix.
MIXES = {
    "timestral": dict(synth="composite", synth_ratio=0.1, crossfade_ratio=0.1, triplets=0),
    "paper": dict(synth="arma", synth_ratio=2 / 256, crossfade_ratio=0.0, triplets=1),
    "real": dict(synth=None, synth_ratio=0.0, crossfade_ratio=0.0, triplets=0),
}
# The recipe of each loss. A flag on the command line wins over the value of the recipe.
LOSSES = {
    "align": dict(width=320, encoder_layers=6, forecaster_layers=6, schedule="constant",
                  latent_sphere="true"),
    "contrastive": dict(width=320, encoder_layers=6, forecaster_layers=6, schedule="constant",
                        latent_sphere="true"),
    "values": dict(width=384, encoder_layers=3, forecaster_layers=3, schedule="cosine",
                   latent_sphere="false"),
}
# The values of a recipe that are not flags.
ALIGN_WEIGHT = 10.0         # L_align at each depth
TAU = {"align": 1.0, "contrastive": 0.3}   # L_rep, and the single contrastive loss
MUP = dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
EMA_TAU_END = 1.0           # the EMA momentum ramps to 1 over the run
MIXUP_ALPHA = 0.2
BETAS, WEIGHT_DECAY = (0.9, 0.98), 0.1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=166000, help="the length of the run")
    p.add_argument("--batch-size", type=int, default=256, help="the rows of a step, of each kind")
    p.add_argument("--seed", type=int, default=20260520)
    p.add_argument("--mix", choices=MIXES, default="timestral")
    p.add_argument("--synth-ratio", type=float, help="the share of synthetic rows")
    p.add_argument("--crossfade-ratio", type=float, help="the share of crossfade rows (timestral)")
    p.add_argument("--triplets", type=int, help="the crossfade triplets of a step (paper)")
    p.add_argument("--mixup-p", type=float, default=0.3)
    p.add_argument("--loss", choices=LOSSES, default="align")
    p.add_argument("--width", type=int)
    p.add_argument("--encoder-layers", type=int)
    p.add_argument("--forecaster-layers", type=int)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--patch-embedding", choices=("gru", "timesfm"), default="gru")
    p.add_argument("--norm", choices=("ewma", "instance"), default="ewma")
    p.add_argument("--time-scale-embedding", choices=("learned", "zero"), default="learned")
    p.add_argument("--latent-sphere", choices=("true", "false"))
    p.add_argument("--conv-kernel", type=int, default=3)
    p.add_argument("--dropkey", type=float, default=0.7)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ema-tau", type=float, default=0.99995, help="0: the teacher copies the student")
    p.add_argument("--sigreg-e", type=float, default=1.0, help="the weight of SIGReg on e")
    p.add_argument("--sigreg-h", type=float, default=1.0, help="the weight of SIGReg on h")
    p.add_argument("--rep-weight", type=float, default=0.1, help="the weight of L_rep")
    p.add_argument("--rollout-depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=10000)
    p.add_argument("--schedule", choices=("constant", "cosine"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-name", default="run")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--save-at", default="250,1000", help="more steps with a numbered save")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--resume", help="a numbered save; its _optimizer.pth must exist")
    p.add_argument("--data-root", help="a local copy of GiftEvalPretrain (tests)")
    p.add_argument("--data-index", help="the record-batch index of --data-root")
    a = p.parse_args(argv)
    for k, v in {**MIXES[a.mix], **LOSSES[a.loss]}.items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if a.mix == "timestral" and a.triplets:
        p.error("--triplets needs --mix paper")
    if a.mix == "paper" and a.crossfade_ratio:
        p.error("--crossfade-ratio needs --mix timestral")
    return a


# ----------------------------------------------------------------------------- the step

def sign_flip(x):
    """Each series times +1 or -1."""
    B, _, C = x.shape
    signs = torch.where(torch.rand(B, 1, C, device=x.device) < 0.5,
                        torch.ones(1, device=x.device), -torch.ones(1, device=x.device))
    return x * signs


def mixup(x, freq_ids, seas_ids, model, p):
    """With the probability p, each row blends with a random partner row, and the label
    embeddings blend with the same weight. The longer left padding of the 2 rows stays 0.
    Returns (x, the 2 blended embeddings or None, the flag)."""
    if p <= 0 or torch.rand(()).item() >= p:
        return x, None, None, False
    a = float(torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample())
    idx = torch.randperm(x.shape[0], device=x.device)
    x_mix = M.zero_union_padding(a * x + (1 - a) * x[idx], x, x[idx])
    embs = [a * t(ids) + (1 - a) * t(ids[idx])
            for t, ids in ((model.freq_embedding, freq_ids), (model.seasonality_embedding, seas_ids))]
    return x_mix, embs[0], embs[1], True


def start_window_anchors(start_mask, P):
    """[B, T, C]: the patches whose next patch starts in the first window of the EWMA."""
    nxt = start_mask[:, P::P]
    return torch.cat([nxt, nxt.new_zeros(nxt.shape[0], 1, nxt.shape[2])], dim=1)


def latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs, args, ema_tau):
    """The loss of --loss align or contrastive, and its terms for the CSV."""
    x_norm = model.rev_norm(x)
    xr = model.inputs(x_norm, freq_ids, seas_ids, freq_embs, seas_embs)
    f, h, e = model(xr)
    teacher = model.teacher(xr)
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    pad = zero_pad | start_window_anchors(model.rev_norm.start_mask, model.W)
    rollout = model.rollout(f, M.window_latent_norm(h, zero_pad), args.rollout_depth)
    terms = {}
    if args.loss == "align":
        total = h.new_zeros(())
        if args.rep_weight:
            terms["l_rep"] = L.rep_loss(h, teacher, pad, TAU["align"])
            total = args.rep_weight * terms["l_rep"]
        for j, f_j in enumerate([f] + rollout):
            T = f_j.shape[1] - j
            la = L.align_loss(f_j if j == 0 else f_j[:, :T], teacher[:, j:], pad[:, :T])
            terms[f"l_align_d{j}"] = la
            total = total + ALIGN_WEIGHT * la
    else:
        copies = L.contrastive_losses(f, h, teacher, rollout, pad, TAU["contrastive"])
        terms = {f"l_joint_d{j}": c for j, c in enumerate(copies)}
        total = copies[0]
        for c in copies[1:]:
            total = total + c
    for name, weight, z in (("sigreg_e", args.sigreg_e, e), ("sigreg_h", args.sigreg_h, h)):
        if weight:
            terms[name] = L.sigreg(z, pad)
            total = total + weight * terms[name]
    # The paper runs logged a diagnostic here that drew a permutation of the rows with no
    # padding, on the device. Keep the draw: the masks of each later step stay the same.
    clean = int((~pad.reshape(pad.shape[0], -1).any(dim=1)).sum())
    n = clean if clean >= 2 else pad.shape[0]
    return total, terms, (lambda: torch.randperm(n, device=x.device) if n > 1 else None)


# ----------------------------------------------------------------------------- the run

def lr_at(step, args):
    """A linear warmup, then a constant rate, or a cosine to 0 at the last step."""
    if step < args.warmup:
        return args.lr * step / args.warmup
    if args.schedule == "constant":
        return args.lr
    span = args.steps - args.warmup
    t = min(max(step - args.warmup, 0), span)
    return 0.0 + 0.5 * (args.lr - 0.0) * (1.0 + math.cos(math.pi * t / span))


def ema_tau_at(step, args):
    """The EMA momentum: a linear ramp from --ema-tau to 1 over the run. 0 stays 0."""
    if args.ema_tau == 0:
        return 0.0
    frac = min(max(step / args.steps, 0.0), 1.0)
    return float(args.ema_tau) + frac * (EMA_TAU_END - float(args.ema_tau))


def build(args, device):
    """The model and its AdamW. muP sets the init and the rate of each parameter group."""
    config = dict(width=args.width, heads=args.heads, encoder_layers=args.encoder_layers,
                  forecaster_layers=args.forecaster_layers, patch_embedding=args.patch_embedding,
                  dropout=args.dropout, dropkey=args.dropkey, conv=args.conv_kernel,
                  dtype="fp32" if args.loss == "values" else "bf16",
                  sphere=args.latent_sphere == "true")
    model = M.Backbone(**config)
    mults = M.mup_setup(model, config, **MUP) if args.loss != "values" else {}
    if args.loss != "values":
        model.make_teacher()
    model.to(device)
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("teacher_"):
            continue
        lr_m, wd_m = mults.get(name, (1.0, 1.0))
        groups.setdefault((lr_m, wd_m), {"params": [], "lr": args.lr * lr_m,
                                         "weight_decay": WEIGHT_DECAY * wd_m, "lr_mult": lr_m})
        groups[(lr_m, wd_m)]["params"].append(p)
    opt = torch.optim.AdamW(list(groups.values()), lr=args.lr, weight_decay=WEIGHT_DECAY, betas=BETAS)
    if args.time_scale_embedding == "zero":                  # ablation row 5: no time scale
        with torch.no_grad():
            for table in (model.freq_embedding, model.seasonality_embedding):
                table.embedding.weight.zero_()
                table.embedding.weight.requires_grad_(False)
    return model, opt


def run_name(save_dir, name):
    """A resumed run writes new files: <name>_r2, then _r3, ..."""
    taken = lambda n: any(f.startswith(n + "_") and f.endswith(".pth") for f in os.listdir(save_dir))
    if not taken(name):
        return name
    k = 2
    while taken(f"{name}_r{k}"):
        k += 1
    return f"{name}_r{k}"


def save(path, model, opt, step, rows):
    """The model, then its training state: the optimizer, the step, the rows that the stream
    gave, and the CPU generators. A resume reads both files."""
    torch.save(model.state_dict(), path)
    torch.save({"optimizer_state_dict": opt.state_dict(), "step": step,
                "hf_rows_consumed": rows[0], "synth_rows_consumed": rows[1],
                "rng_state_torch": torch.get_rng_state(), "rng_state_numpy": np.random.get_state()},
               path[:-4] + "_optimizer.pth")
    print(f"  -> saved {path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    name = run_name(args.save_dir, args.run_name)
    model, opt = build(args, device)
    start, rows_done = 0, [0, 0]
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        state = torch.load(args.resume[:-4] + "_optimizer.pth", map_location=device, weights_only=False)
        opt.load_state_dict(state["optimizer_state_dict"])
        start, rows_done = state["step"], [state["hf_rows_consumed"], state["synth_rows_consumed"]]
        torch.set_rng_state(state["rng_state_torch"].cpu())
        np.random.set_state(state["rng_state_numpy"])
        print(f"resumed {args.resume} at step {start}")
    rows = data.step_rows(args.batch_size, args.synth_ratio, args.crossfade_ratio, args.triplets)
    batches = data.batches(args.batch_size, args.synth, args.synth_ratio, args.crossfade_ratio,
                           args.triplets, seed=args.seed, position=rows_done[0],
                           index=args.data_index, root=args.data_root)
    print(f"{name}: {sum(p.numel() for n, p in model.named_parameters() if not n.startswith('teacher_')):,} "
          f"parameters, {args.steps} steps of {rows['real']} real + {rows['synth']} synthetic + "
          f"{rows['cross']} crossfade + {rows['triplet']} triplet rows, loss {args.loss}", flush=True)
    save_at = {int(s) for s in args.save_at.split(",") if s}
    log = open(os.path.join(args.save_dir, f"{name}_losses.csv"), "a", newline="")
    writer = None
    t_last, timing = time.time(), 0.0
    for step in range(start + 1, args.steps + 1):
        t_step = time.perf_counter()
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        model.train()
        opt.zero_grad()
        x, freq_ids, seas_ids = next(batches)
        freq_ids, seas_ids = freq_ids.to(device), seas_ids.to(device)
        rows_done[0] += rows["real"]
        rows_done[1] += rows["synth"]
        x = sign_flip(x.to(device))
        x, freq_embs, seas_embs, mixed = mixup(x, freq_ids, seas_ids, model, args.mixup_p)
        ema_tau = ema_tau_at(step, args)
        loss, terms, draw = latent_objective(model, x, freq_ids, seas_ids, freq_embs, seas_embs,
                                             args, ema_tau)
        loss_val = loss.item()
        if not math.isfinite(loss_val):
            raise SystemExit(f"step {step}: the loss is {loss_val}")
        loss.backward()
        opt.step()
        if args.loss != "values":
            model.update_teacher(ema_tau)
        draw()
        timing += time.perf_counter() - t_step
        row = {"step": step, "loss": loss_val, "hf_rows_consumed": rows_done[0],
               "synth_rows_consumed": rows_done[1], "mixup_applied": int(mixed)}
        if args.loss != "values":
            row["ema_tau"] = ema_tau
        if args.loss == "align":
            row["rep_w"] = args.rep_weight
        row.update({k: v.item() for k, v in terms.items()})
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
            save(os.path.join(args.save_dir, f"{name}_{step // 1000}k.pth"), model, opt, step, rows_done)
    log.close()
    save(os.path.join(args.save_dir, f"{name}_final.pth"), model, opt, args.steps, rows_done)


if __name__ == "__main__":
    main()
