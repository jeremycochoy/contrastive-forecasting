"""The GIFT-Eval scores of a backbone of the paper, on the 97 configurations.

    python3 score.py --backbone X.pth --head Y.pth   # our models: strategy B4
    python3 score.py --backbone Z.pth                # the Moirai-style model: A2V
    python3 score.py --backbone T.pth --head Y.pth --decode advance   # the decode of Timestral

B4: the encoder reads the last 1,024 values of a window. The forecaster rolls the latents out,
one patch at a time, and the head decodes each rolled latent into 9 quantiles of 16 values. 64
windows go through the model together. A2V: the Moirai-style model forecasts one patch with its
own value head, and reads its median back as values, until the horizon is full.

A Timestral backbone (TimestralBackbone.roll_out): its forecaster reads at most the last 64
latents. With the query tokens, one pass gives the latents of a block of patches. Its head gives
the 21 quantiles of Timestral. Each forecast holds them, and the CRPS reads the 9 levels of the
paper, 0.1 to 0.9, which are 9 of the 21: thus GM-CRPS stays the metric of the other models.

The advance decode (--decode advance) is the decode of Timestral, for a Timestral backbone with
query tokens only (timestral forecaster.py:396, _block_ar_decode). One pass of B4 gives the next
block of 4 patches at most, in the frame at the end of its context. The medians of the block go
on the end of the values, the window keeps its last 1,024 values, and the next pass starts. B4
gives its forecasts to the forecaster again as latents, and the training does not give such
latents to the forecaster. For a horizon of 4 patches or less, the 2 decodes give the same
forecast. The refine step of Timestral (_refine_block) is not in the decode: the head trains the
4 patches of a block in one frame.

Each configuration gives one row of all_results.csv, in the format of the GIFT-Eval leaderboard.
summary.txt gives GM-MASE and GM-CRPS: the geometric means over the configurations of the MASE
and of the CRPS, each divided by the value of the seasonal naive. Then it gives the 2 values of
each term: short, medium and long.
"""
import argparse
import csv
import math
import os
import re
import time
import warnings

import gluonts.model.evaluation
import numpy as np
import torch
from gluonts.dataset.util import forecast_start
from gluonts.ev.metrics import (MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE,
                                MeanWeightedSumQuantileLoss)
from gluonts.model import evaluate_model
from gluonts.model.forecast import Quantile, QuantileForecast
from gluonts.time_feature import get_seasonality
from gift_eval.data import Dataset

import data
import loss as L
import model as M
from train_head import P, Q, ResBlockHead, load_head

warnings.filterwarnings("ignore", category=FutureWarning)   # pandas: the old frequency names

CONTEXT = 1024               # the values that the backbone reads before a forecast
FORECAST_BATCH = 64          # the windows of one B4 pass (fewer for a long horizon)
MODEL_NAME = "contrastive_tiny"   # the model column of the paper tables
NAIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper", "data", "gift_eval",
                     "seasonal_naive.csv")
LEVELS = list(L.QUANTILES)   # the levels of the CRPS: those of the paper, also for a head of 21 levels
# The advance decode puts 0 on the end of the values for a median that is not finite or that is
# not below this limit (timestral forecaster.py:438, replace_extreme_values).
FEEDBACK_LIMIT = 1e30
GM = {"GM-MASE": "MASE[0.5]", "GM-CRPS": "mean_weighted_sum_quantile_loss"}   # summary.txt: the columns
TERMS = ("short", "medium", "long")

# The 97 configurations: each dataset has a short term, and these have a medium and a long term.
SHORT = ("m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T "
         "electricity/H electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital "
         "covid_deaths us_births/D us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W "
         "temperature_rain_with_missing kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D "
         "car_parts_with_missing restaurant hierarchical_sales/D hierarchical_sales/W "
         "LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T SZ_TAXI/H M_DENSE/H M_DENSE/D "
         "ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W jena_weather/10T "
         "jena_weather/H jena_weather/D bitbrains_fast_storage/5T bitbrains_fast_storage/H "
         "bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T "
         "bizitobs_l2c/H").split()
MED_LONG = ("electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H "
            "LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H "
            "jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T "
            "bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H").split()
PRETTY = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
          "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}
# (domain, frequency of a dataset name with no frequency, variates) of each dataset.
DATASETS = {
    "m4_yearly": ("Econ/Fin", "A", 1), "m4_quarterly": ("Econ/Fin", "Q", 1),
    "m4_monthly": ("Econ/Fin", "M", 1), "m4_weekly": ("Econ/Fin", "W", 1),
    "m4_daily": ("Econ/Fin", "D", 1), "m4_hourly": ("Econ/Fin", "H", 1),
    "electricity": ("Energy", "W", 1), "ett1": ("Energy", "W", 7), "ett2": ("Energy", "W", 7),
    "solar": ("Energy", "W", 1), "hospital": ("Healthcare", "M", 1),
    "covid_deaths": ("Healthcare", "D", 1), "us_births": ("Healthcare", "M", 1),
    "saugeen": ("Nature", "M", 1), "temperature_rain": ("Nature", "D", 1),
    "kdd_cup_2018": ("Nature", "D", 1), "jena_weather": ("Nature", "D", 21),
    "car_parts": ("Sales", "M", 1), "restaurant": ("Sales", "D", 1),
    "hierarchical_sales": ("Sales", "W-WED", 1), "loop_seattle": ("Transport", "D", 1),
    "sz_taxi": ("Transport", "H", 1), "m_dense": ("Transport", "D", 1),
    "bitbrains_fast_storage": ("Web/CloudOps", "H", 2), "bitbrains_rnd": ("Web/CloudOps", "H", 2),
    "bizitobs_application": ("Web/CloudOps", "10S", 2),
    "bizitobs_service": ("Web/CloudOps", "10S", 2), "bizitobs_l2c": ("Web/CloudOps", "H", 7),
}
METRICS = [MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(), SMAPE(),
           MSIS(), RMSE(), NRMSE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=LEVELS)]
COLUMNS = ["MSE[mean]", "MSE[0.5]", "MAE[0.5]", "MASE[0.5]", "MAPE[0.5]", "sMAPE[0.5]", "MSIS",
           "RMSE[mean]", "NRMSE[mean]", "ND[0.5]", "mean_weighted_sum_quantile_loss"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, help="a save of train.py")
    p.add_argument("--head", help="a head of train_head.py. None: the value heads of the backbone")
    p.add_argument("--decode", choices=("b4", "advance"), default="b4",
                   help="the decode of a head. advance: the decode of Timestral, for a Timestral "
                        "backbone with query tokens only")
    p.add_argument("--out", help="the folder of the results (default: gift_eval_results, and "
                                 "gift_eval_results_advance with --decode advance)")
    p.add_argument("--configs", help="a regular expression: only the configurations "
                                     "<dataset>/<term> that it finds")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true",
                   help="keep the rows of <out>/all_results.csv and score the other configurations")
    p.add_argument("--data", default=os.environ.get("GIFT_EVAL"),
                   help="the GIFT-Eval data (default: $GIFT_EVAL)")
    args = p.parse_args(argv)
    args.out = args.out or ("gift_eval_results" if args.decode == "b4" else "gift_eval_results_advance")
    return args


# ----------------------------------------------------------------------------- gluonts

def seasonal_error(series, seasonality, time_axis=0):
    """gluonts.ev.ts_stats.seasonal_error, with slices in place of np.take: the same floats.
    On a long history, np.take took most of the time of the eval."""
    n = series.shape[time_axis]
    s = 1 if seasonality > n else seasonality
    part = lambda a, b: series[(slice(None),) * (time_axis % series.ndim) + (slice(a, b),)]
    return np.abs(part(s, n) - part(0, n - s)).mean(axis=time_axis, keepdims=True)


_PARSE, _FROM_STR, _PARSED = Quantile.parse, Quantile.from_str, {}


def parsed_once(parser, quantile):
    """The metrics ask each forecast for its quantiles many times, and gluonts parses a
    quantile name each time. Keep each result: a parse depends on its argument only."""
    if type(quantile) not in (float, str):
        return parser(quantile)
    key = (parser, type(quantile), repr(quantile))
    if key not in _PARSED:
        _PARSED[key] = parser(quantile)
    return _PARSED[key]


def fast_gluonts():
    gluonts.model.evaluation.seasonal_error = seasonal_error
    Quantile.parse = classmethod(lambda cls, quantile: parsed_once(_PARSE, quantile))
    Quantile.from_str = classmethod(lambda cls, quantile: parsed_once(_FROM_STR, quantile))


def configs(pattern=None):
    """[(dataset, term)] of the 97 configurations, in the order of the paper tables."""
    out = [(name, term) for name in sorted(set(SHORT + MED_LONG))
           for term in (("short", "medium", "long") if name in MED_LONG else ("short",))]
    return [(d, t) for d, t in out if pattern is None or re.search(pattern, f"{d}/{t}")]


def config_name(dataset, term):
    """("<pretty dataset>/<frequency>/<term>", the key of DATASETS)."""
    key, _, freq = dataset.partition("/")
    key = PRETTY.get(key.lower(), key.lower())
    return f"{key}/{freq or DATASETS[key][1]}/{term}", key


# ----------------------------------------------------------------------------- the forecasts

def context(item):
    """[1024, 1]: the last 1,024 values of a window, with zeros on the left of a shorter one.
    The missing values before the first value become padding, as in training. A later
    missing value takes the value before it."""
    target = np.asarray(item["target"], dtype=np.float32)
    missing = np.isnan(target)
    if missing.all():
        target = np.zeros_like(target)
    elif missing.any():
        first = int(np.argmax(~missing))
        target, missing = target[first:], missing[first:]
        last = np.where(missing, 0, np.arange(len(target)))
        np.maximum.accumulate(last, out=last)
        target = target[last]
    target = target[-CONTEXT:]
    padded = np.concatenate([np.zeros(CONTEXT - len(target), np.float32), target])
    return torch.from_numpy(padded)[:, None]


def encode(backbone, xr, pad=None):
    """h [n, T, H]: the latents of the encoder layers (one channel). ``pad`` [n, T, 1]: the
    patches of left padding (a Timestral backbone)."""
    if isinstance(backbone, M.TimestralBackbone):
        return backbone.encode(xr, pad)[0][:, :, 0]
    x = backbone.sphere(backbone.transformer.input_to_latent(xr))[:, :, 0]
    mask = M.causal_mask(x.shape[1], x.device)
    for layer in backbone.transformer.encoder_layers:
        x = layer(x, mask)
    return x


def roll_out(backbone, h, real, steps):
    """[n, steps, H]: the latents after the context. Each output of the forecaster goes back in
    as the next latent, at the mean norm of h over the real patches of its window."""
    if isinstance(backbone, M.TimestralBackbone):
        return backbone.roll_out(h, real, steps)
    norms = h.float().norm(dim=-1)
    count = real.sum(1)
    mean = (norms * real).sum(1) / count.clamp_min(1)
    scale = torch.where(count > 0, mean, norms.mean(1)).view(-1, 1, 1)
    seq, rolled = h, []
    for _ in range(steps):
        token = backbone.forecaster(seq)[:, -1:]
        rolled.append(token)
        fed = token * (scale / token.float().norm(dim=-1, keepdim=True).clamp_min(1e-12))
        seq = torch.cat([seq, fed.to(seq.dtype)], dim=1)
    return torch.cat(rolled, dim=1)


class Forecaster:
    """The gluonts predictor of one configuration: B4 or the advance decode (``decode``) with a
    head, else A2V. B4 forecasts FORECAST_BATCH windows at a time. A pass holds at most the latents
    of FORECAST_BATCH windows with a horizon as long as the context, so a long horizon gets fewer
    windows."""

    def __init__(self, backbone, head, horizon, freq, device, decode="b4"):
        self.backbone, self.head, self.horizon, self.device = backbone, head, horizon, device
        self.decode = decode
        self.labels = data.freq_labels(freq)
        self.levels = LEVELS if head is None else list(head.levels)
        if head is None:
            self.size, self.batch = M.INFERENCE_SIZE[M.frequency_class(freq)], 1
        else:
            n_ctx = CONTEXT // P
            self.steps = math.ceil(horizon / P)
            self.batch = max(1, min(FORECAST_BATCH,
                                    2 * FORECAST_BATCH * n_ctx // (n_ctx + self.steps)))

    def predict(self, dataset):
        items = []
        for item in dataset:
            items.append(item)
            if len(items) == self.batch:
                yield from self.forecasts(items)
                items = []
        if items:
            yield from self.forecasts(items)

    def forecasts(self, items):
        x = torch.stack([context(item) for item in items]).to(self.device)
        raw = self.quantiles(x)
        median = self.levels.index(0.5)
        for item, quantiles in zip(items, raw):
            quantiles = quantiles[:, :, 0].astype(np.float64)
            quantiles = np.nan_to_num(quantiles, nan=0.0, posinf=0.0, neginf=0.0)
            # The median is the mean forecast too.
            yield QuantileForecast(np.concatenate([quantiles[median:median + 1], quantiles]),
                                   start_date=forecast_start(item),
                                   forecast_keys=["mean"] + [str(q) for q in self.levels],
                                   item_id=item.get("item_id", None))

    def ids(self, n):
        return [torch.full((n,), i, dtype=torch.long, device=self.device) for i in self.labels]

    def quantiles(self, x):
        """[n, Q, horizon, 1]: the Q quantiles of the windows x [n, 1024, 1], with the decode of
        the forecaster (A2V: one window)."""
        if self.head is None:
            return self.a2v(x)
        return self.advance(x) if self.decode == "advance" else self.b4(x)

    @torch.no_grad()
    def b4(self, x):
        """[n, Q, horizon, 1]: the Q quantiles of n windows, strategy B4."""
        return self.b4_values(x, self.horizon).permute(0, 2, 3, 1).cpu().numpy()

    @torch.no_grad()
    def b4_values(self, x, length):
        """[n, 1, Q, length]: the Q quantiles of the next ``length`` values of the n windows x
        [n, T_raw, 1] (B4), in the units of x. The resblock head decodes the rolled latents alone. The
        other heads read the context too (the attention head through a causal mask): the positions
        after the context are the forecast."""
        backbone, (n, T_raw, _) = self.backbone, x.shape
        norm = backbone.rev_norm
        x_norm = norm(x, T_raw) if isinstance(norm, M.MeanStdNorm) else norm(x)
        pad = M.patch_padding(norm.pad_mask, P)
        h = encode(backbone, backbone.inputs(x_norm, *self.ids(n), pad=norm.pad_mask), pad)
        real = ~pad[:, :, 0]
        seq = torch.cat([h, roll_out(backbone, h, real, math.ceil(length / P))], dim=1)
        T = h.shape[1]
        out = self.head(seq[:, T:]) if isinstance(self.head, ResBlockHead) else self.head(seq)[:, T:]
        values = out.movedim(1, -2).reshape(n, 1, len(self.levels), -1)[..., :length]
        # The statistics of the normaliser at the last value of the context of each window. The
        # input block of Timestral also takes the asinh: sinh inverts it.
        stdev, mean = (t[:, -1, :].reshape(n, 1, 1, 1) for t in (norm.stdev, norm.mean))
        if isinstance(norm, M.CausalNorm):
            values = torch.sinh(values)
        return values * stdev.clamp(min=getattr(norm, "eps", 1e-5)) + mean

    @torch.no_grad()
    def advance(self, x):
        """[n, Q, horizon, 1]: the advance decode (timestral forecaster.py:396, _block_ar_decode).
        One pass of B4 gives the values of the next block of patches, in the frame at the end of
        its context. Their medians go on the end of x, x keeps its last T_raw values, and the next
        pass starts."""
        blocks, left, median = [], self.horizon, self.levels.index(0.5)
        while left > 0:
            blocks.append(self.b4_values(x, min(self.backbone.block_size * P, left)))
            left -= blocks[-1].shape[-1]
            fed = blocks[-1][:, 0, median].unsqueeze(-1)   # [n, values, 1]
            fed = torch.where(fed.isfinite() & (fed.abs() < FEEDBACK_LIMIT), fed, torch.zeros_like(fed))
            x = torch.cat([x, fed], dim=1)[:, -x.shape[1]:]
        return torch.cat(blocks, dim=-1).permute(0, 2, 3, 1).cpu().numpy()

    @torch.no_grad()
    def a2v(self, x):
        """[1, 9, horizon, 1] of one window. The value head of the patch size of the frequency
        gives 9 quantiles of the next patch. Its median goes on the end of the context, and the
        context drops as many values at its start."""
        backbone, size, out, left = self.backbone, self.size, [], self.horizon
        value_head = backbone.value_heads[str(size)]
        while left > 0:
            f, _, _ = backbone(backbone.inputs(backbone.rev_norm(x), *self.ids(1), patch=size))
            # The head reads each position, as the paper eval did. The last one is the forecast.
            q = value_head(f[:, :, 0]).unflatten(-1, (Q, size))[:, -1]
            q = q * backbone.rev_norm.stdev[:, -1:, :].clamp(min=1e-5) + backbone.rev_norm.mean[:, -1:, :]
            out.append(q[..., :min(size, left)].cpu())
            left -= size
            if left > 0:
                x = torch.cat([x[:, size:], q[:, Q // 2, :size].T.unsqueeze(0)], dim=1)
        return torch.cat(out, dim=-1).permute(1, 2, 0).numpy()[None]


# ----------------------------------------------------------------------------- the run

def read_scores(path):
    """{configuration: {column: value}}: the rows of an all_results.csv."""
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return {row[0]: dict(zip(COLUMNS, map(float, row[2:2 + len(COLUMNS)]))) for row in rows}


def summary(scores, path):
    """summary.txt: the MASE of each configuration over the seasonal naive, then GM-MASE and
    GM-CRPS over the configurations with a naive value, then over those of each term."""
    with open(NAIVE) as f:
        naive = {row["dataset"]: row for row in csv.DictReader(f)}
    lines = [f"{'Config':<45} {'MASE':>8} {'SN_MASE':>8} {'Relative':>10}"]
    logs = {}   # {configuration: {column: the log of its value over the value of the seasonal naive}}
    for name, res in sorted(scores.items()):
        sn = float(naive[name]["eval_metrics/MASE[0.5]"]) if name in naive else float("nan")
        lines.append(f"{name:<45} {res['MASE[0.5]']:>8.4f} {sn:>8.4f} {res['MASE[0.5]'] / sn:>10.4f}")
        if sn > 0:
            logs[name] = {c: np.log(res[c] / float(naive[name][f"eval_metrics/{c}"])) for c in GM.values()}
    gm = lambda names, column: np.exp(np.mean([logs[name][column] for name in names]))
    tail = [f"{label} ({len(logs)} configs): {gm(logs, column):.4f}" for label, column in GM.items()]
    for term in TERMS:
        names = [name for name in logs if name.endswith(f"/{term}")]
        if names:
            tail.append(f"{term} ({len(names)} configs): "
                        + ", ".join(f"{label} {gm(names, column):.4f}" for label, column in GM.items()))
    with open(path, "w") as f:
        f.write("\n".join(lines + tail) + "\n")
    print("\n".join(tail), flush=True)


def main(argv=None):
    started, args = time.time(), parse_args(argv)
    if not args.data:
        raise SystemExit("give --data <the GIFT-Eval data folder>, or set GIFT_EVAL")
    device = torch.device(args.device)
    backbone = M.load_backbone(args.backbone, device, "fp32")   # the precision of the paper scores
    head = None if args.head is None else load_head(args.head, backbone.width).to(device)
    if head is None and backbone.value_heads is None:
        raise SystemExit("this backbone has no value head: give --head")
    if args.decode == "advance" and (head is None or not backbone.query_tokens):
        raise SystemExit("--decode advance needs a Timestral backbone with query tokens, and --head")
    os.environ["GIFT_EVAL"] = args.data   # the library reads its folder from this variable
    fast_gluonts()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "all_results.csv")
    scores = read_scores(path) if args.resume and os.path.exists(path) else {}
    with open(path, "a" if scores else "w", newline="") as f:
        writer = csv.writer(f)
        if not scores:
            writer.writerow(["dataset", "model"] + [f"eval_metrics/{c}" for c in COLUMNS]
                            + ["domain", "num_variates"])
        for dataset_name, term in configs(args.configs):
            t0 = time.time()
            name, key = config_name(dataset_name, term)
            if name in scores:      # --resume: scored before
                continue
            multivariate = Dataset(name=dataset_name, term=term, to_univariate=False).target_dim > 1
            dataset = Dataset(name=dataset_name, term=term, to_univariate=multivariate)
            forecaster = Forecaster(backbone, head, dataset.prediction_length, dataset.freq, device, args.decode)
            res = evaluate_model(forecaster, test_data=dataset.test_data, metrics=METRICS,
                                 batch_size=512, axis=None, mask_invalid_label=True,
                                 allow_nan_forecast=False, seasonality=get_seasonality(dataset.freq))
            scores[name] = {c: res[c][0] for c in COLUMNS}
            domain, _, variates = DATASETS[key]
            writer.writerow([name, MODEL_NAME] + [res[c][0] for c in COLUMNS] + [domain, variates])
            f.flush()
            print(f"{name:<45} MASE={scores[name]['MASE[0.5]']:8.4f}  ({time.time() - t0:.1f} s)", flush=True)
    summary(scores, os.path.join(args.out, "summary.txt"))
    print(f"{len(scores)} configurations in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
