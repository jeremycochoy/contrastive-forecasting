"""Training windows of GiftEvalPretrain where a checkpoint forecasts badly (card #19, the question of the user).

    failure_examples.py <checkpoint folder> <windows> <seed> <out.pkl>

Draws `windows` univariate windows of 8,192 steps from the stream (the Moirai weights, a seed that no training used).
Each window keeps its last H steps as the truth, H the GIFT-Eval short-term horizon of the frequency of its source,
and the model forecasts them from the rest (the padding is missing). The error of a window is the MASE of the median
(seasonality of GluonTS), divided by the MASE of the seasonal naive forecast: above 1, the model is worse than the
seasonal naive one. A window needs an observed horizon and 3 seasons of context. Writes `out.pkl` with each scored
window (source, error ratio, MASE) and, for the worst window of each source, its last 6 H steps of context, the
truth, the 0.1, 0.5 and 0.9 quantiles and the seasonal naive forecast. Runs on the box, with no Hugging Face access.
"""

import collections
import gzip
import json
import pickle
import sys
from contextlib import closing

import numpy as np
import torch
from gluonts.time_feature import get_seasonality

from timestral_repro.cf.gift_pretrain import load_index
from timestral_repro.data import gift_stream_factory
from timestral_repro.ewma import load_forecaster

WINDOW = 8192
SHORT_HORIZON = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14}  # GIFT-Eval (M4). 48 for the other frequencies
INDEX = "/workspace/tr/timestral_repro/cf/gift_pretrain_index.json.gz"


def base_freq(code: str) -> str:
    return {"MS": "M", "Y": "A"}.get(code.split("-")[0], code.split("-")[0])


def horizon(freq: str) -> int:
    return SHORT_HORIZON.get(base_freq(freq).lstrip("0123456789"), 48)


def mase(forecast: np.ndarray, truth: np.ndarray, history: np.ndarray, m: int) -> float:
    scale = np.mean(np.abs(history[m:] - history[:-m]))
    return float(np.mean(np.abs(forecast - truth)) / scale) if scale > 0 else np.nan


def main() -> None:
    folder, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    freqs = {name: s["freq"] for name, s in json.load(gzip.open(INDEX, "rt"))["sources"].items()}
    forecaster = load_forecaster(folder, device="cuda", max_context=WINDOW)
    levels = list(forecaster.quantile_levels)
    pick = [levels.index(q) for q in (0.1, 0.5, 0.9)]
    stream = iter(gift_stream_factory(WINDOW, seed, load_index(None), "/workspace/gift")(256))
    rows, worst = [], {}
    with closing(stream):
        while len(rows) < count:
            x, observed, ids = next(stream)
            groups = collections.defaultdict(list)  # one forecast call per horizon
            for b, window_id in enumerate(ids):
                h, m = horizon(freqs[window_id.source]), get_seasonality(freqs[window_id.source])
                obs = observed[b, :, 0].numpy()
                if obs[-h:].all() and obs[:-h].sum() >= 3 * m + h:
                    groups[(h, m)].append(b)
            for (h, m), members in groups.items():
                values = x[members, :, 0].numpy().astype(np.float64)
                values[~observed[members, :, 0].numpy()] = np.nan
                context = values[:, None, :-h].astype(np.float32)
                with torch.no_grad():
                    q = forecaster.forecast(context, h).quantiles[:, 0][..., pick].float().cpu().numpy()
                for k, b in enumerate(members):
                    hist, truth = values[k, :-h], values[k, -h:]
                    hist = hist[np.isfinite(hist)]
                    naive = np.resize(hist[-m:], h)  # the last season, repeated
                    model_mase, naive_mase = mase(q[k, :, 1], truth, hist, m), mase(naive, truth, hist, m)
                    if not (np.isfinite(model_mase) and np.isfinite(naive_mase) and naive_mase > 0):
                        continue
                    ratio = model_mase / naive_mase
                    source = ids[b].source
                    rows.append((source, ratio, model_mase))
                    if ratio > worst.get(source, (-1,))[0]:
                        worst[source] = (ratio, model_mase, hist[-6 * h:], truth, q[k], naive)
    with open(out, "wb") as f:
        pickle.dump({"rows": rows, "worst": worst}, f)
    print(f"{len(rows)} windows scored, {len(worst)} sources", flush=True)


if __name__ == "__main__":
    main()
