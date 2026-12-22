"""The windows of issue #525 and their labels.

The 97 configurations of score.py, univariate rows (each variate is one row, the default protocol of score.py). The
GIFT-Eval validation split: Dataset(...).validation_dataset, each series cut before its test windows. At most ROWS rows
for each configuration, drawn with the seed SEED. The window of a row: its last 32,768 values, the training window of
the 3 models, as score.context builds it with the missing rule of Timestral (NaN on the left of a short series, and NaN
in place of a value that is not finite).

The labels of a window: the configuration, the dataset, the term, the frequency, the domain
(gift-eval dataset_properties.json), the observed values of the window and their bin, the series, and the identity of
the window (latents.window_id: identical windows get the same identity). A series is a variate of a GIFT-Eval item, at
each frequency and term: the probes and the rotation fits hold out whole series.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import latents  # noqa: E402
import score  # noqa: E402

ROWS, SEED = 256, 0
PROPERTIES = Path("/home/jupyter/workspaces/gift-eval/notebooks/dataset_properties.json")
OBSERVED_BINS = ("under 512", "512 to 4,096", "over 4,096")


def observed_bin(count):
    """The bin of a count of observed values (OBSERVED_BINS)."""
    if count < 512:
        return OBSERVED_BINS[0]
    return OBSERVED_BINS[1] if count <= 4096 else OBSERVED_BINS[2]


def domains(path=PROPERTIES):
    """{dataset key: domain} of the 28 GIFT-Eval datasets."""
    return {key: value["domain"] for key, value in json.loads(Path(path).read_text()).items()}


def validation_rows(dataset_name, term):
    """(rows, freq): the univariate rows of the validation split of a configuration, and its frequency."""
    from gift_eval.data import Dataset
    whole = Dataset(name=dataset_name, term=term, to_univariate=False)
    dataset = Dataset(name=dataset_name, term=term, to_univariate=True) if whole.target_dim > 1 else whole
    return list(dataset.validation_dataset), dataset.freq


def drawn(count, rows=ROWS, seed=SEED):
    """The indices of the rows to keep: all of them, or ``rows`` of them drawn with the seed, in their order."""
    if count <= rows:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, rows, replace=False))


def config_windows(dataset_name, term, window, keys_domains, rows=ROWS, seed=SEED):
    """(windows [m, window] float32, labels: a list of dicts, freq) of one configuration."""
    entries, freq = validation_rows(dataset_name, term)
    name, key = score.config_name(dataset_name, term)
    windows, labels = [], []
    for i in drawn(len(entries), rows, seed):
        x = score.context_values(entries[i]["target"], window, "timestral")[:, 0].numpy()
        observed = int(np.isfinite(x).sum())
        windows.append(x)
        labels.append({"config": name, "dataset_name": dataset_name, "dataset": key, "term": term,
                       "frequency": name.split("/")[1], "domain": keys_domains[key], "observed": observed,
                       "observed_bin": observed_bin(observed), "series": f"{key}/{entries[i]['item_id']}",
                       "window_id": latents.window_id(x)})
    return np.stack(windows), labels, freq


def gift_eval_ready():
    """Stop when GIFT_EVAL does not give the data folder. gift_eval reads it from this variable."""
    if not os.environ.get("GIFT_EVAL"):
        raise SystemExit("set GIFT_EVAL to the GIFT-Eval data folder")
    warnings.filterwarnings("ignore", category=FutureWarning)   # pandas: the old frequency names
