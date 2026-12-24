"""Round 5 of --covariates (#513): the MASE of each series of one GIFT-Eval configuration in the 2 protocols of
score.py, univariate and multivariate, with one backbone and one head. The values of each (window, variate) row of the
output CSV: the MASE in each protocol, the seasonal error, the context (its length, its missing values, its first
real patch), the statistics of the normaliser at the end of the context, and the largest forecast. Then the script
prints the mean MASE of each protocol (the MASE of score.py) and the worst rows.

    python3 mv_outlier.py --code <code folder> --backbone X.pth --head Y.pth \
        --config bitbrains_fast_storage/5T/long --out series.csv
"""
import argparse
import csv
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
    p.add_argument("--config", required=True, help="<dataset>/<term>, for example bitbrains_fast_storage/5T/long")
    p.add_argument("--data", default=os.environ.get("GIFT_EVAL", "/home/jupyter/workspaces/gift-eval-data"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory-mib", type=int, default=1500, help="the cap of the allocator of the process on the GPU")
    p.add_argument("--max-items", type=int, help="only the first windows of the configuration")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def medians(forecasts):
    """[n, horizon, D]: the median of each QuantileForecast."""
    return np.stack([np.asarray(f.quantile(0.5)).reshape(f.prediction_length, -1) for f in forecasts])


def first_real_patch(values, length, patch=16):
    """The first patch of the context of score.py (context_values) with a value that is not left padding."""
    x = values.numpy()[:, 0]
    nonzero = np.flatnonzero(x != 0)
    return (int(nonzero[0]) // patch) if len(nonzero) else length // patch


def run(args):
    sys.path.insert(0, args.code)
    os.environ["GIFT_EVAL"] = args.data
    import model as M
    import score as S
    from gift_eval.data import Dataset
    from gluonts.time_feature import get_seasonality
    from train_head import load_head
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_mib / (torch.cuda.get_device_properties(0).total_memory
                                                                       / 2 ** 20))
    backbone = M.load_backbone(args.backbone, device, "fp32")
    head = load_head(args.head, backbone.width).to(device)
    name, term = args.config.rsplit("/", 1)
    whole = Dataset(name=name, term=term, to_univariate=False)
    D, rows = whole.target_dim, whole.target_dim + whole.past_feat_dynamic_real_dim
    mv = S.Forecaster(backbone, head, whole.prediction_length, whole.freq, device, None, rows)
    uv = S.Forecaster(backbone, head, whole.prediction_length, whole.freq, device, None, 0)
    season = get_seasonality(whole.freq)
    pairs = list(zip(whole.test_data.input, whole.test_data.label))[:args.max_items]
    out = []
    for at in range(0, len(pairs), mv.batch):
        chunk = pairs[at:at + mv.batch]
        items = [i for i, _ in chunk]
        med_mv = medians(list(mv.joint_forecasts(items)))                        # [n, H, D]
        stats = backbone.rev_norm.mean[:, -1, 0].cpu().numpy(), backbone.rev_norm.stdev[:, -1, 0].cpu().numpy()
        singles = [{**item, "target": np.atleast_2d(item["target"])[d]} for item in items for d in range(D)]
        for single in singles:
            single.pop("past_feat_dynamic_real", None)
        med_uv = medians(list(uv.forecasts(singles))).reshape(len(items), D, -1).transpose(0, 2, 1)
        for k, (item, label) in enumerate(chunk):
            out += describe(at + k, item, label, med_mv[k], med_uv[k], stats, k * rows, mv.context, season, S)
        print(f"{min(at + mv.batch, len(pairs))} of {len(pairs)} windows", flush=True)
    write(out, args.out)
    summarize(out)


def describe(index, item, label, med_mv, med_uv, stats, row0, length, season, S):
    """The rows of the CSV of one window: one for each target variate."""
    target = np.atleast_2d(np.asarray(item["target"], dtype=np.float64))
    truth = np.ma.masked_invalid(np.atleast_2d(np.asarray(label["target"], dtype=np.float64)))
    past = item.get("past_feat_dynamic_real")
    covariates = [] if past is None else list(np.atleast_2d(np.asarray(past, dtype=np.float32)))
    cov_first = [first_real_patch(S.context_values(v, length), length) for v in covariates]
    se = S.seasonal_error(np.ma.masked_invalid(target), season, time_axis=-1)[:, 0]
    rows = []
    for d in range(target.shape[0]):
        err = lambda med: float(np.ma.abs(truth[d] - med[:, d]).mean() / se[d])
        ctx = S.context_values(target[d], length)
        rows.append(dict(
            window=index, item_id=item.get("item_id"), start=str(item["start"]), variate=d,
            mase_uv=err(med_uv), mase_mv=err(med_mv), seasonal_error=float(se[d]),
            length=target.shape[1], nan=int(np.isnan(target[d]).sum()),
            leading_nan=int(np.argmax(~np.isnan(target[d]))) if not np.isnan(target[d]).all() else target.shape[1],
            first_patch=first_real_patch(ctx, length), last=float(target[d, -1]),
            norm_mean=float(stats[0][row0 + d]), norm_std=float(stats[1][row0 + d]),
            label_abs=float(np.ma.abs(truth[d]).mean()), max_uv=float(np.abs(med_uv[:, d]).max()),
            max_mv=float(np.abs(med_mv[:, d]).max()), cov_first=" ".join(map(str, cov_first)),
            cov_zero=" ".join(str(int(not np.nan_to_num(c).any())) for c in covariates)))
    return rows


def write(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    mean = lambda key: np.mean([r[key] for r in rows])
    print(f"mean MASE: univariate {mean('mase_uv'):.4f}, multivariate {mean('mase_mv'):.4f} ({len(rows)} rows)")
    worst = sorted(rows, key=lambda r: -r["mase_mv"])[:12]
    keys = ("window", "item_id", "variate", "mase_uv", "mase_mv", "seasonal_error", "first_patch", "norm_mean",
            "norm_std", "label_abs", "max_uv", "max_mv", "cov_first", "cov_zero")
    print("\t".join(keys))
    for r in worst:
        print("\t".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys))


if __name__ == "__main__":
    run(parse_args())
