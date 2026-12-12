"""Round 5 of --covariates (#513): the forecast of one window of a GIFT-Eval configuration with some sets of rows,
to find the rows and the stage (encoder or rollout) that change the forecast of a target in score.py --mode
multivariate. For each case: the largest and the mean absolute median of each target, the largest head output before
sinh (the asinh space of the input block), and the MASE of each target.

    python3 mv_window.py --backbone X.pth --head Y.pth --config bitbrains_fast_storage/5T/long --window 2262
"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")


def parse_args(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", default=os.path.abspath(os.path.join(here, "..", "..", "..", "..")))
    p.add_argument("--backbone", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--window", type=int, required=True, help="the index of the window in the test data")
    p.add_argument("--data", default=os.environ.get("GIFT_EVAL", "/home/jupyter/workspaces/gift-eval-data"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory-mib", type=int, default=1500)
    return p.parse_args(argv)


@torch.no_grad()
def forecast(fc, x, encode_series, rollout_series, M, S):
    """(values [n, Q, horizon], head [n, Q, horizon]): Forecaster.b4 with one Series for the encoder and one for the
    rollout (None: each row alone). head: the output of the head before sinh."""
    backbone, (n, T_raw, _) = fc.backbone, x.shape
    norm = backbone.rev_norm
    x_norm = norm(x)
    pad = M.patch_padding(norm.pad_mask, S.P)
    h = S.encode(backbone, backbone.inputs(x_norm, *fc.ids(n), pad=norm.pad_mask), pad, encode_series)
    real = ~pad[:, :, 0]
    rolled = S.roll_out(backbone, h, real, fc.steps, rollout_series)
    out = fc.head(rolled)
    raw = out.movedim(1, -2).reshape(n, len(fc.levels), -1)[..., :fc.horizon]
    stdev, mean = (t[:, -1, :].reshape(n, 1, 1) for t in (norm.stdev, norm.mean))
    values = torch.sinh(raw) * stdev.clamp(min=norm.eps) + mean
    return values.cpu().numpy(), raw.cpu().numpy()


def run(args):
    sys.path.insert(0, args.code)
    os.environ["GIFT_EVAL"] = args.data
    import model as M
    import score as S
    import timestral_blocks as TB
    from gift_eval.data import Dataset
    from gluonts.time_feature import get_seasonality
    from train_head import load_head
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
        torch.cuda.set_per_process_memory_fraction(args.memory_mib / total)
    backbone = M.load_backbone(args.backbone, device, "fp32")
    head = load_head(args.head, backbone.width).to(device)
    name, term = args.config.rsplit("/", 1)
    whole = Dataset(name=name, term=term, to_univariate=False)
    item, label = list(zip(whole.test_data.input, whole.test_data.label))[args.window]
    fc = S.Forecaster(backbone, head, whole.prediction_length, whole.freq, device, None, 1)
    target = np.atleast_2d(np.asarray(item["target"], dtype=np.float32))
    covariates = list(np.atleast_2d(np.asarray(item["past_feat_dynamic_real"], dtype=np.float32)))
    D, truth = len(target), np.atleast_2d(np.asarray(label["target"], dtype=np.float64))
    se = S.seasonal_error(np.ma.masked_invalid(target.astype(np.float64)), get_seasonality(whole.freq), time_axis=-1)
    rows = torch.stack([S.context_values(v, fc.context) for v in list(target) + covariates]).to(device)
    median = fc.levels.index(0.5)
    print(f"{args.config} window {args.window} ({item['item_id']}): {D} targets, {len(covariates)} past covariates")
    print(f"{'case':<48} " + "  ".join(f"target {d}: max |median|, mean |median|, max |median| before sinh, MASE"
                                         for d in range(D)))

    def case(label_, keep, encode_rows=True, rollout_rows=True, x=rows):
        roles = torch.tensor([TB.ROLE_TARGET if k < D else TB.ROLE_PAST_COV for k in keep])
        series = M.Series(torch.zeros(len(keep), dtype=torch.long), roles, device)
        values, raw = forecast(fc, x[keep], series if encode_rows else None, series if rollout_rows else None, M, S)
        parts = []
        for d in [k for k in keep if k < D]:
            med = values[keep.index(d), median]
            mase = float(np.ma.abs(np.ma.masked_invalid(truth[d]) - med).mean() / se[d, 0])
            parts.append(f"{np.abs(med).max():10.4g} {np.abs(med).mean():10.4g} "
                         f"{np.abs(raw[keep.index(d), median]).max():7.3f} {mase:10.4g}")
        print(f"{label_:<48} " + "  ".join(parts), flush=True)

    targets, all_rows = list(range(D)), list(range(D + len(covariates)))
    for d in targets:
        case(f"univariate: target {d} alone", [d], False, False)
    case("multivariate: all rows (score.py)", all_rows)
    case("targets only", targets)
    for k in range(len(covariates)):
        case(f"targets + covariate {k}", targets + [D + k])
    for k in range(len(covariates)):
        case(f"all rows but covariate {k}", [r for r in all_rows if r != D + k])
    case("all rows, the encoder only (rollout alone)", all_rows, True, False)
    case("all rows, the rollout only (encoder alone)", all_rows, False, True)
    start = int(min(np.flatnonzero(rows[d, :, 0].cpu().numpy() != 0)[0] for d in targets))
    cut = rows.clone()
    cut[D:, :start] = 0.0   # left padding: the covariates start with the first real value of the targets
    case(f"all rows, the covariates cut to value {start}", all_rows, x=cut)

if __name__ == "__main__":
    run(parse_args())
