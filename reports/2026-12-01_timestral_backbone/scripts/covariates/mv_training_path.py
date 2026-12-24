"""Round 5 of --covariates (#513): the first pass of the rollout of score.py --mode multivariate against the training
pass of the query tokens (TimestralBackbone.queries, with the series and TB.reading_queries as tiled_queries), on
one window of a GIFT-Eval configuration. The rollout reads the last T - K latents and gives K query tokens. The
training pass reads the same T - K latents, then K latents that no query token reads, with one block of the last K
patches. The script prints the largest difference of the 2 outputs, and the median of each target of the 2 paths.

    python3 mv_training_path.py --backbone X.pth --head Y.pth --config bitbrains_fast_storage/5T/long --window 2262
"""
import os
import sys

import numpy as np
import torch

from mv_window import parse_args


@torch.no_grad()
def run(args):
    sys.path.insert(0, args.code)
    os.environ["GIFT_EVAL"] = args.data
    import model as M
    import score as S
    import timestral_blocks as TB
    from gift_eval.data import Dataset
    from train_head import load_head
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
        torch.cuda.set_per_process_memory_fraction(args.memory_mib / total)
    backbone = M.load_backbone(args.backbone, device, "fp32")
    head = load_head(args.head, backbone.width).to(device)
    name, term = args.config.rsplit("/", 1)
    whole = Dataset(name=name, term=term, to_univariate=False)
    item = list(whole.test_data.input)[args.window]
    fc = S.Forecaster(backbone, head, whole.prediction_length, whole.freq, device, None, 1)
    target = list(np.atleast_2d(np.asarray(item["target"], dtype=np.float32)))
    covariates = list(np.atleast_2d(np.asarray(item["past_feat_dynamic_real"], dtype=np.float32)))
    x = torch.stack([S.context_values(v, fc.context) for v in target + covariates]).to(device)
    roles = torch.tensor([TB.ROLE_TARGET] * len(target) + [TB.ROLE_PAST_COV] * len(covariates))
    series = M.Series(torch.zeros(len(roles), dtype=torch.long), roles, device)
    norm = backbone.rev_norm
    x_norm = norm(x)
    pad = M.patch_padding(norm.pad_mask, S.P)
    h = S.encode(backbone, backbone.inputs(x_norm, *fc.ids(len(x)), pad=norm.pad_mask), pad, series)
    real = ~pad[:, :, 0]
    T, K = backbone.window, backbone.block_size
    rolled = backbone.roll_out(h, real, K, series)                                  # [n, K, H]
    valid = TB.key_validity(~real)[:, K:]
    shifted = torch.cat([h[:, K:], torch.zeros_like(h[:, :K])], dim=1)             # [n, T, H]
    valid = torch.cat([valid, torch.zeros_like(valid[:, :K])], dim=1)
    p = torch.arange(T, device=device)[None].expand(len(x), T)
    anchor, active = torch.where(p >= T - K, T - K, 0), p >= T - K
    active = TB.reading_queries(anchor, active, valid)
    trained = backbone.queries(shifted, valid, anchor, active, series)[:, T - K:]  # [n, K, H]
    targets = torch.arange(len(target))
    print(f"{args.config} window {args.window}: the query outputs of the {len(target)} targets, rollout against "
          f"training pass: largest difference {float((rolled - trained)[targets].abs().max()):.3g} (largest value "
          f"{float(rolled[targets].abs().max()):.3g})")
    median = fc.levels.index(0.5)
    stdev, mean = (t[:, -1, 0] for t in (norm.stdev, norm.mean))
    for name_, q in (("rollout", rolled), ("training pass", trained)):
        raw = head(q).movedim(1, -2).reshape(len(x), len(fc.levels), -1)[:, median]
        values = torch.sinh(raw) * stdev[:, None].clamp(min=norm.eps) + mean[:, None]
        print(f"{name_:<14} the median of the first {K * S.P} values, largest: "
              + ", ".join(f"target {d} {float(values[d].abs().max()):.4g}" for d in range(len(target))))


if __name__ == "__main__":
    run(parse_args())
