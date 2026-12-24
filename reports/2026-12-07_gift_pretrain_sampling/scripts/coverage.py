"""How much of each GiftEvalPretrain source a run of timestral_repro saw, with the sampler of cf/gift_pretrain.py.

    python coverage.py   # needs numpy and pandas. Reads the index of timestral_repro and gift_row_lengths.npz

The sampler (a copy of Moirai 1.0, uni2ts lotsa_v1_weighted): a family f (a source, or all the ERA5 or CMIP6 years)
with probability slots_f / sum, slots = ceil(rows x weight). Then a row uniformly (ERA5, CMIP6) or in proportion to its
length. Then n ~ U{1..cap} variates per field, and one crop start, uniform. Each draw is with replacement. Thus a value at
position t of a row gets Poisson(lambda_t) visits in a run, lambda_t = draws_f x P(row) x E[n]/d x
covers(t) / (L - W + 1), where covers(t) = min(t + 1, L - t, W, L - W + 1) counts the crop starts that cover t (a row
shorter than the window W is read whole by each draw of it).

Per source: its values, the share of the draws, the passes (mean visits per value: values read / values held), and the
share of its values seen at least once, for the D2Z run (332,000 steps, window 8,192, 204 GiftEvalPretrain rows a step)
and phase 2 (80,000 steps, window 32,768, 52 rows a step). Also the windows of one epoch: the non-overlapping windows
of W values of all the variates (ceil(L / W) per variate of a row). Writes coverage.csv.
"""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
INDEX = Path("/home/jupyter/timestral-reproduction/timestral_repro/cf/gift_pretrain_index.json.gz")
MAX_DIM = 128
FAMILY_PREFIXES = ("era5_", "cmip6_")
RUNS = {"d2z": (332_000, 8_192, 204), "phase2": (80_000, 32_768, 52)}  # steps, window, GiftEvalPretrain rows a step


def caps(dims: tuple) -> list:
    """The largest count of variates a draw cuts per field (variate_caps of gift_pretrain.py)."""
    total = sum(dims)
    return [max(1, min(d, MAX_DIM * d // total)) if d else 0 for d in dims]


def family(name: str) -> str:
    return next((p[:-1] for p in FAMILY_PREFIXES if name.startswith(p)), name)


def seen_share(lengths: np.ndarray, rate: np.ndarray, window: int) -> np.ndarray:
    """The share of the values of each row with 1 or more visits. `rate`: the expected visits of the row's crop
    starts, each start rate / (L - W + 1) (a row shorter than W: one start that covers all)."""
    out = np.empty(len(lengths))
    short = lengths < window
    out[short] = 1 - np.exp(-rate[short])
    L, r = lengths[~short].astype(float), rate[~short]
    m = np.minimum(window, L - window + 1)  # the plateau of covers(t)
    a = r / (L - window + 1)  # visits per covering start
    ramp = np.where(m > 1, (m - 1) - np.exp(-a) * (1 - np.exp(-a * (m - 1))) / -np.expm1(-a), 0.0)
    out[~short] = (2 * ramp + (L - 2 * (m - 1)) * (1 - np.exp(-a * m))) / L
    return out


def table() -> pd.DataFrame:
    index = json.load(gzip.open(INDEX, "rt"))["sources"]
    lengths = np.load(HERE / "gift_row_lengths.npz")
    fams = {}
    for name, src in index.items():
        f = fams.setdefault(family(name), {"slots": 0, "members": [], "uniform": src["uniform"],
                                           "dims": (src["target_dim"], src["cov_dim"])})
        f["slots"] += math.ceil(src["rows"] * src["weight"])
        f["members"].append(name)
    total_slots = sum(f["slots"] for f in fams.values())
    mean_windows = sum(f["slots"] / total_slots * sum((1 + c) / 2 for c in caps(f["dims"]) if c) for f in fams.values())
    rows = []
    for fam_name, f in fams.items():
        p_family = f["slots"] / total_slots
        d, c = f["dims"], caps(f["dims"])
        draw_variates = sum((1 + cap) / 2 for cap in c if cap)  # E[windows a draw cuts]
        fam_rows = sum(len(lengths[m]) for m in f["members"])
        fam_length = sum(int(lengths[m].sum()) for m in f["members"])
        for name in f["members"]:
            L = lengths[name]
            p_row = np.full(len(L), 1 / fam_rows) if f["uniform"] else L / fam_length
            values = int(L.sum()) * sum(d)
            entry = {"source": name, "family": fam_name, "rows": len(L), "median_length": int(np.median(L)),
                     "values": values, "variates": sum(d), "draw_share": p_family * p_row.sum()}
            for run, (steps, window, real) in RUNS.items():
                draws = steps * real / mean_windows * p_family
                read = draws * (p_row * draw_variates * np.minimum(L, window)).sum()
                seen = sum(dim * L * seen_share(L, draws * p_row * (1 + cap) / 2 / dim, window)
                           for dim, cap in zip(d, c) if dim)
                entry[f"passes_{run}"] = read / values
                entry[f"seen_{run}"] = seen.sum() / values
                entry[f"epoch_windows_{window}"] = int(np.ceil(L / window).sum()) * sum(d)
            rows.append(entry)
    return pd.DataFrame(rows).sort_values("values", ascending=False)


if __name__ == "__main__":
    t = table()
    t.to_csv(HERE / "coverage.csv", index=False)
    print(f"{len(t)} sources, {t['rows'].sum():,} rows, {t['values'].sum() / 1e9:.1f} B values")
