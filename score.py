"""The GIFT-Eval scores of a backbone of the paper, on the 97 configurations.

    python3 score.py --backbone X.pth --head Y.pth   # our models: strategy B4
    python3 score.py --backbone Z.pth                # the Moirai-style model: A2V

B4: the encoder reads the last values of a window, as many as the training window of the
backbone: 1,024, or the --window of a Timestral backbone. --context cuts them to fewer values.
The forecaster rolls the latents out, one patch at a time, and the head decodes each rolled
latent into 9 quantiles of 16 values. 64 windows go through the model together. A2V: the
Moirai-style model forecasts one patch with its own value head, and reads its median back as
values, until the horizon is full.

A Timestral backbone (TimestralBackbone.roll_out): its forecaster reads at most the last T
latents, T the patches of its training window (64 at 1,024 values). With the query tokens, one
pass puts the query tokens of a block of at most K patches (the forecast block of the training: 8
at 1,024 values, 32 at 4,096) after at most the last T - K latents, and the query latents go
back in as latents for the next pass.
Its head gives the 21 quantiles of Timestral. Each forecast holds them, and the CRPS reads the 9
levels of the paper, 0.1 to 0.9, which are 9 of the 21: thus GM-CRPS stays the metric of the
other models.

--mode multivariate (the protocol of the published scores of Timestral, timestral-reproduction score.py): the
variates of a series stay together, and `past_feat_dynamic_real` gives past covariates. The rows of a series read
each other in the variate attention of a Timestral backbone with the query tokens, and a past covariate row reads no
target row. In the rollout, a past covariate row is blank after the context. A configuration with no multivariate
target and no covariate gives the score of the default protocol, univariate: --copy-from copies its row from a
score of that protocol.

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
import timestral_blocks as TB
from train_head import Q, ResBlockHead, load_head

warnings.filterwarnings("ignore", category=FutureWarning)   # pandas: the old frequency names

FORECAST_BATCH = 64          # the windows of one B4 pass (fewer for a long horizon)
MODEL_NAME = "contrastive_tiny"   # the model column of the paper tables
NAIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper", "data", "gift_eval",
                     "seasonal_naive.csv")
LEVELS = list(L.QUANTILES)   # the levels of the CRPS: those of the paper, also for a head of 21 levels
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


def check_context(out, context, resume, mode="univariate", decode="ours"):
    """<out>/context.txt holds the values of the context of the scores in <out>, then the mode when it is not
    univariate, then the decode when it is not "ours". A --resume keeps the rows of <out>: stop when they come from
    another context, mode or decode. Then write the context of this score."""
    path = os.path.join(out, "context.txt")
    now = str(context) if mode == "univariate" else f"{context} {mode}"
    now += "" if decode == "ours" else f" decode {decode}"
    before = open(path).read().strip() if os.path.exists(path) else None
    if resume and before not in (None, now):
        raise SystemExit(f"{out} holds the scores of a context of {before} values, not {now}: give another --out")
    with open(path, "w") as f:
        f.write(f"{now}\n")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, help="a save of train.py")
    p.add_argument("--head", help="a head of train_head.py. None: the value heads of the backbone")
    p.add_argument("--out", default="gift_eval_results", help="the folder of the results")
    p.add_argument("--configs", help="a regular expression: only the configurations "
                                     "<dataset>/<term> that it finds")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true",
                   help="keep the rows of <out>/all_results.csv and score the other configurations")
    p.add_argument("--data", default=os.environ.get("GIFT_EVAL"),
                   help="the GIFT-Eval data (default: $GIFT_EVAL)")
    p.add_argument("--context", type=int,
                   help="B4: the values that the backbone reads before a forecast, a multiple of its patch (16 or 32) up to the training "
                        "window of the backbone (default: that window, 1024 or the --window of a Timestral backbone)")
    p.add_argument("--decode", choices=("timestral", "ours"), default="timestral",
                   help="B4: timestral (the default), the decode of the Timestral forecaster: the mean of the forecasts "
                        "of the context and of its negative, each in [min - 1e4 s, max + 1e4 s] of the context (s: its "
                        "last scale), 0 as the floor when the context has no negative value, and passes that read the "
                        "full context. ours: the decode before #518")
    p.add_argument("--mode", choices=("univariate", "multivariate"), default="univariate",
                   help="univariate (the default): each variate is a series of its own, with no covariate. "
                        "multivariate: the variates of a series together, with past_feat_dynamic_real as past "
                        "covariates. It needs a Timestral backbone with the query tokens")
    p.add_argument("--copy-from", help="--mode multivariate: the all_results.csv of the univariate score of the same "
                                       "backbone, head and context. The configurations with no multivariate target "
                                       "and no covariate copy their row from it")
    return p.parse_args(argv)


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

def context(item, length, missing="zeros"):
    """[length, 1]: the last `length` values of a window, in the rows of training of the rules
    ``missing`` (model.MISSING_RULES). "timestral": NaN on the left of a shorter window, and NaN in
    place of each value that is not finite (data.cut_window). "zeros" (the rules before #518): zeros
    on the left of a shorter window. The missing values before the first value become padding, and a
    later missing value takes the value before it."""
    return context_values(item["target"], length, missing)


def context_values(values, length, missing="zeros"):
    """[length, 1]: context() of the values of one variate."""
    if missing == "timestral":
        piece = np.asarray(values, dtype=np.float32)[-length:]
        padded = np.full(length, np.nan, dtype=np.float32)
        padded[length - len(piece):] = np.where(np.isfinite(piece), piece, np.nan)
        return torch.from_numpy(padded)[:, None]
    target = np.asarray(values, dtype=np.float32)
    missing = np.isnan(target)
    if missing.all():
        target = np.zeros_like(target)
    elif missing.any():
        first = int(np.argmax(~missing))
        target, missing = target[first:], missing[first:]
        last = np.where(missing, 0, np.arange(len(target)))
        np.maximum.accumulate(last, out=last)
        target = target[last]
    target = target[-length:]
    padded = np.concatenate([np.zeros(length - len(target), np.float32), target])
    return torch.from_numpy(padded)[:, None]


def encode(backbone, xr, pad=None, series=None):
    """h [n, T, H]: the latents of the encoder layers (one channel). ``pad`` [n, T, 1]: the
    patches with no observed value (a Timestral backbone). ``series``: the M.Series of the rows (--mode
    multivariate)."""
    if isinstance(backbone, M.TimestralBackbone):
        return backbone.encode(xr, pad, series=series)[0][:, :, 0]
    x = backbone.sphere(backbone.transformer.input_to_latent(xr))[:, :, 0]
    mask = M.causal_mask(x.shape[1], x.device)
    for layer in backbone.transformer.encoder_layers:
        x = layer(x, mask)
    return x


def roll_out(backbone, h, real, steps, series=None, full_context=False):
    """[n, steps, H]: the latents after the context. Each output of the forecaster goes back in
    as the next latent, at the mean norm of h over the real patches of its window. ``series``:
    see encode. ``full_context``: see M.TimestralBackbone.roll_out."""
    if isinstance(backbone, M.TimestralBackbone):
        return backbone.roll_out(h, real, steps, series, full_context)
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


QUANTILE_CAP = 1e4   # timestral forecaster.py, quantile_real_cap_k


def cap_forecasts(values, x, missing, scale, k=QUANTILE_CAP):
    """values [n, 1, Q, horizon] in [min - k s, max + k s] of the observed values of each context x [n, T, 1]
    (timestral forecaster.py, _cap_quantiles). ``missing`` [n, T, 1]: the values that are not observed. ``scale``
    [n, 1, 1, 1]: the scale of the normaliser at the last value of the context."""
    observed, s = ~missing, scale * k
    low = torch.where(observed, x, torch.inf).amin(dim=(1, 2)).nan_to_num(posinf=0.0).view(-1, 1, 1, 1)
    high = torch.where(observed, x, -torch.inf).amax(dim=(1, 2)).nan_to_num(neginf=0.0).view(-1, 1, 1, 1)
    return torch.maximum(torch.minimum(values, high + s), low - s)


def nonnegative(x):
    """[n] bool: each finite value of the context x [n, T, 1] is 0 or more, and one exists (timestral forecaster.py,
    nonnegative_context)."""
    seen = x.isfinite()
    return (seen.any(dim=(1, 2)) & ((x >= 0) | ~seen).all(dim=(1, 2))).cpu().numpy()


class Forecaster:
    """The gluonts predictor of one configuration: B4 with a head, else A2V. B4 forecasts
    FORECAST_BATCH windows at a time. A pass holds at most the latents of FORECAST_BATCH windows
    with a horizon as long as the context, so a long horizon gets fewer windows. ``context``: the
    values that the backbone reads (None: its training window)."""

    def __init__(self, backbone, head, horizon, freq, device, context=None, rows=0, decode="timestral"):
        self.backbone, self.head, self.horizon, self.device = backbone, head, horizon, device
        self.decode = decode   # "timestral": the decode of the Timestral forecaster (decoded), "ours": the decode before #518
        self.context = context or backbone.window * backbone.W
        self.labels = data.freq_labels(freq)
        self.levels = LEVELS if head is None else list(head.levels)
        self.rows = rows   # --mode multivariate: the rows of a series (its variates and covariates), else 0
        if head is None:
            self.size, self.batch = M.INFERENCE_SIZE[M.frequency_class(freq)], 1
        else:
            n_ctx = self.context // backbone.W
            self.steps = math.ceil(horizon / backbone.W)
            self.batch = max(1, min(FORECAST_BATCH,
                                    2 * FORECAST_BATCH * n_ctx // (n_ctx + self.steps)) // max(rows, 1))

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
        if self.rows:
            yield from self.joint_forecasts(items)
            return
        x = torch.stack([context(item, self.context, self.backbone.missing) for item in items]).to(self.device)
        raw = self.decoded(x) if self.head is not None else self.a2v(x)
        median = self.levels.index(0.5)
        for item, quantiles in zip(items, raw):
            quantiles = quantiles[:, :, 0].astype(np.float64)
            quantiles = np.nan_to_num(quantiles, nan=0.0, posinf=0.0, neginf=0.0)
            # The median is the mean forecast too.
            yield QuantileForecast(np.concatenate([quantiles[median:median + 1], quantiles]),
                                   start_date=forecast_start(item),
                                   forecast_keys=["mean"] + [str(q) for q in self.levels],
                                   item_id=item.get("item_id", None))

    def joint_forecasts(self, items):
        """The forecasts of --mode multivariate: the variates of each series, then its past covariates, as the rows
        of one series. The forecast of a series of D variates holds [Q + 1, horizon, D] values ([Q + 1, horizon]
        for one variate)."""
        rows, ids, roles = [], [], []
        for i, item in enumerate(items):
            target = np.atleast_2d(np.asarray(item["target"], dtype=np.float32))
            past = item.get("past_feat_dynamic_real")
            covariates = [] if past is None else list(np.atleast_2d(np.asarray(past, dtype=np.float32)))
            rows += [context_values(v, self.context, self.backbone.missing) for v in list(target) + covariates]
            ids += [i] * (len(target) + len(covariates))
            roles += [TB.ROLE_TARGET] * len(target) + [TB.ROLE_PAST_COV] * len(covariates)
        series = M.Series(torch.tensor(ids), torch.tensor(roles), self.device)
        raw = self.decoded(torch.stack(rows).to(self.device), series)[:, :, :, 0]   # [rows, Q, horizon]
        median, ids, roles = self.levels.index(0.5), np.array(ids), np.array(roles)
        for i, item in enumerate(items):
            quantiles = raw[(ids == i) & (roles == TB.ROLE_TARGET)].transpose(1, 2, 0).astype(np.float64)
            quantiles = np.nan_to_num(quantiles, nan=0.0, posinf=0.0, neginf=0.0)
            arrays = np.concatenate([quantiles[median:median + 1], quantiles])
            yield QuantileForecast(arrays[..., 0] if np.ndim(item["target"]) == 1 else arrays,
                                   start_date=forecast_start(item),
                                   forecast_keys=["mean"] + [str(q) for q in self.levels],
                                   item_id=item.get("item_id", None))

    def ids(self, n):
        return [torch.full((n,), i, dtype=torch.long, device=self.device) for i in self.labels]

    def decoded(self, x, series=None):
        """[n, Q, horizon, 1] of B4. With the decode of Timestral (timestral forecaster.py, forecast): the mean of the
        forecasts of x and of -x (each capped in b4), with the levels of -x the other way, then 0 as the floor of each
        window whose context has no negative value."""
        q = self.b4(x, series)
        if self.decode != "timestral":
            return q
        q = 0.5 * (q + -self.b4(-x, series)[:, ::-1])
        return np.where(nonnegative(x)[:, None, None, None], np.maximum(q, 0.0), q)

    @torch.no_grad()
    def b4(self, x, series=None):
        """[n, Q, horizon, 1]: the Q quantiles of n windows. The resblock head decodes the rolled
        latents alone. The other heads read the context too (the attention head through a causal
        mask): the positions after the context are the forecast."""
        backbone, (n, T_raw, _) = self.backbone, x.shape
        norm = backbone.rev_norm
        x_norm = norm(x, T_raw) if isinstance(norm, M.MeanStdNorm) else norm(x)
        pad = M.patch_padding(norm.pad_mask, backbone.W)
        h = encode(backbone, backbone.inputs(x_norm, *self.ids(n), pad=norm.pad_mask), pad, series)
        real = ~pad[:, :, 0]
        seq = torch.cat([h, roll_out(backbone, h, real, self.steps, series, self.decode == "timestral")], dim=1)
        T = h.shape[1]
        out = self.head(seq[:, T:]) if isinstance(self.head, ResBlockHead) else self.head(seq)[:, T:]
        values = out.movedim(1, -2).reshape(n, 1, len(self.levels), -1)[..., :self.horizon]
        # The statistics of the normaliser at the last value of the context of each window. The
        # input block of Timestral also takes the asinh: sinh inverts it.
        stdev, mean = (t[:, -1, :].reshape(n, 1, 1, 1) for t in (norm.stdev, norm.mean))
        if isinstance(norm, M.CausalNorm):
            values = torch.sinh(values)
        scale = stdev.clamp(min=getattr(norm, "eps", 1e-5))
        values = values * scale + mean
        if self.decode == "timestral":
            values = cap_forecasts(values, x, norm.pad_mask, scale)
        return values.permute(0, 2, 3, 1).cpu().numpy()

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
    return {name: dict(zip(COLUMNS, map(float, row[2:2 + len(COLUMNS)]))) for name, row in read_rows(path).items()}


def read_rows(path):
    """{configuration: its row}: the rows of an all_results.csv, as text."""
    with open(path) as f:
        return {row[0]: row for row in list(csv.reader(f))[1:]}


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
    M.fuse_frozen(backbone, device)
    head = None if args.head is None else load_head(args.head, backbone.width).to(device)
    if head is None and backbone.value_heads is None:
        raise SystemExit("this backbone has no value head: give --head")
    if args.context is not None and head is None:
        raise SystemExit("--context needs --head: the value heads of the Moirai-style model read their 1,024 values")
    if head is not None and head.patch != backbone.W:
        raise SystemExit(f"the head gives patches of {head.patch} values, the backbone reads patches of {backbone.W}")
    if args.context is not None and (args.context % backbone.W or not 0 < args.context <= backbone.window * backbone.W):
        raise SystemExit(f"--context: a multiple of {backbone.W} values (the patch), 1 to {backbone.window} patches (the "
                         "training window of the backbone)")
    joint = args.mode == "multivariate"
    if joint and (head is None or not (isinstance(backbone, M.TimestralBackbone) and backbone.query_tokens)):
        raise SystemExit("--mode multivariate needs --head and a Timestral backbone with the query tokens")
    if args.copy_from and not joint:
        raise SystemExit("--copy-from needs --mode multivariate")
    copies = read_rows(args.copy_from) if args.copy_from else {}
    os.environ["GIFT_EVAL"] = args.data   # the library reads its folder from this variable
    fast_gluonts()
    os.makedirs(args.out, exist_ok=True)
    check_context(args.out, args.context or backbone.window * backbone.W, args.resume, args.mode, args.decode)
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
            whole = Dataset(name=dataset_name, term=term, to_univariate=False)
            multivariate = whole.target_dim > 1
            rows = whole.target_dim + whole.past_feat_dynamic_real_dim
            if joint and rows == 1 and name in copies:   # the score of the univariate protocol
                scores[name] = dict(zip(COLUMNS, map(float, copies[name][2:2 + len(COLUMNS)])))
                writer.writerow(copies[name])
                print(f"{name:<45} MASE={scores[name]['MASE[0.5]']:8.4f}  (copied)", flush=True)
                continue
            joint_rows = rows if joint and rows > 1 else 0
            dataset = whole if joint_rows else Dataset(name=dataset_name, term=term, to_univariate=multivariate)
            forecaster = Forecaster(backbone, head, dataset.prediction_length, dataset.freq, device, args.context,
                                    joint_rows, args.decode)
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
