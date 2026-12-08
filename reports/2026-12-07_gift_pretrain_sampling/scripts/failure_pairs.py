"""failure_examples.py for 2 checkpoints on the same training windows: each window gets the forecast of both.

    failure_pairs.py <name A>=<folder A> <name B>=<folder B> <windows> <seed> <out.pkl>

The windows, the horizon and the error ratio (MASE of the median / MASE of the seasonal naive forecast) are those of
failure_examples.py. For each checkpoint and each source, keeps the window where this checkpoint has its highest
ratio, with the last 6 horizons of context, the truth, the 0.1, 0.5 and 0.9 quantiles of both checkpoints and the
seasonal naive forecast. Writes `rows` (source, ratio A, ratio B) and `worst` {name: {source: example}}.
"""

import collections
import pickle
import sys
from contextlib import closing

import numpy as np
import torch
from gluonts.time_feature import get_seasonality

from failure_examples import INDEX, WINDOW, horizon, mase
from timestral_repro.cf.gift_pretrain import load_index
from timestral_repro.data import gift_stream_factory
from timestral_repro.ewma import load_forecaster


def quantiles(forecaster, context: np.ndarray, h: int) -> np.ndarray:
    levels = list(forecaster.quantile_levels)
    with torch.no_grad():
        q = forecaster.forecast(context, h).quantiles[:, 0].float().cpu().numpy()
    return q[..., [levels.index(0.1), levels.index(0.5), levels.index(0.9)]]


def main() -> None:
    import gzip
    import json
    (name_a, folder_a), (name_b, folder_b) = (arg.split("=", 1) for arg in sys.argv[1:3])
    count, seed, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    freqs = {name: s["freq"] for name, s in json.load(gzip.open(INDEX, "rt"))["sources"].items()}
    models = [load_forecaster(f, device="cuda", max_context=WINDOW) for f in (folder_a, folder_b)]
    stream = iter(gift_stream_factory(WINDOW, seed, load_index(None), "/workspace/gift")(256))
    rows, worst = [], {name_a: {}, name_b: {}}
    with closing(stream):
        while len(rows) < count:
            x, observed, ids = next(stream)
            groups = collections.defaultdict(list)
            for b, window_id in enumerate(ids):
                h, m = horizon(freqs[window_id.source]), get_seasonality(freqs[window_id.source])
                obs = observed[b, :, 0].numpy()
                if obs[-h:].all() and obs[:-h].sum() >= 3 * m + h:
                    groups[(h, m)].append(b)
            for (h, m), members in groups.items():
                values = x[members, :, 0].numpy().astype(np.float64)
                values[~observed[members, :, 0].numpy()] = np.nan
                context = values[:, None, :-h].astype(np.float32)
                qa, qb = (quantiles(model, context, h) for model in models)
                for k, b in enumerate(members):
                    hist, truth = values[k, :-h], values[k, -h:]
                    hist = hist[np.isfinite(hist)]
                    naive = np.resize(hist[-m:], h)
                    naive_mase = mase(naive, truth, hist, m)
                    if not (np.isfinite(naive_mase) and naive_mase > 0):  # a flat truth that the naive forecast hits
                        continue
                    ratios = [mase(q[k, :, 1], truth, hist, m) / naive_mase for q in (qa, qb)]
                    if not all(np.isfinite(ratios)):
                        continue
                    source = ids[b].source
                    rows.append((source, *ratios))
                    example = (*ratios, hist[-6 * h:], truth, qa[k], qb[k], naive)
                    for name, ratio in zip((name_a, name_b), ratios):
                        if ratio > worst[name].get(source, (-1.0,) * 2)[0 if name == name_a else 1]:
                            worst[name][source] = example
    with open(out, "wb") as f:
        pickle.dump({"names": (name_a, name_b), "rows": rows, "worst": worst}, f)
    print(f"{len(rows)} windows scored", flush=True)


if __name__ == "__main__":
    main()
