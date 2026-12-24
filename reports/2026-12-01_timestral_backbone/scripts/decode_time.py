"""The time of a full score of the 97 configurations with each decode of score.py: B4 and advance.

    export GIFT_EVAL=<the GIFT-Eval data> CUDA_VISIBLE_DEVICES=1
    python3 reports/2026-12-01_timestral_backbone/scripts/decode_time.py --backbone T.pth --head H.pth \
        --reference D.pth --reference-head DH.pth --reference-log D.log --out reports/2026-12-01_timestral_backbone/results

A score has 2 parts: the passes of the model, and the rest (the data, the windows and the metrics of gluonts). The
script times one pass of 64 windows (score.FORECAST_BATCH) at each horizon of GIFT-Eval: B4 and advance with the
backbone T, and B4 with the reference backbone D. It counts the passes of each configuration in the data. The log of
a full score of D (score.py gives the time of each configuration) less the passes of D gives the rest of each
configuration. The time of a decode is the rest plus its passes. The weights of T do not change the time: a save of
2 steps with the flags of the run is sufficient.
"""
import argparse
import csv
import math
import re
import statistics
import sys
import time
from pathlib import Path

import torch
from gift_eval.data import Dataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
import score  # noqa: E402
from train_head import P, load_head  # noqa: E402

REPEATS = 5
DECODES = ("b4", "advance")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("backbone", "head", "reference", "reference-head", "reference-log", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def passes(dataset_name, term):
    """(the horizon in patches, the passes of 64 windows) of a configuration. Each variate is a series."""
    ds = Dataset(name=dataset_name, term=term, to_univariate=False)
    windows = len(ds.hf_dataset) * ds.target_dim * ds.windows
    return math.ceil(ds.prediction_length / P), math.ceil(windows / score.FORECAST_BATCH)


@torch.no_grad()
def pass_time(backbone, head, steps, decode, device):
    """The median time (s) of the forecast of 64 windows at a horizon of ``steps`` patches."""
    forecaster = score.Forecaster(backbone, head, steps * P, "H", device, decode)
    x = (10.0 + torch.cumsum(torch.randn(score.FORECAST_BATCH, score.CONTEXT, 1), dim=1)).to(device)
    forecaster.quantiles(x)   # the first call holds the start of CUDA
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        forecaster.quantiles(x)   # the values go back to the CPU, thus the GPU work is complete
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def logged_times(path):
    """{configuration: s}: the time of each configuration in a log of score.py."""
    text = Path(path).read_text()
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\S+)\s+MASE=.*\(([\d.]+) s\)$", text, re.M)}


def main():
    args = parse_args()
    device = torch.device(args.device)
    configs = {score.config_name(d, t)[0]: passes(d, t) for d, t in score.configs()}
    horizons = sorted({steps for steps, _ in configs.values()})
    models = {"b4": (args.backbone, args.head, "b4"), "advance": (args.backbone, args.head, "advance"),
              "reference": (args.reference, args.reference_head, "b4")}
    per_pass = {}
    for name, (backbone_path, head_path, decode) in models.items():
        backbone = M.load_backbone(backbone_path, device, "fp32")
        head = load_head(head_path, backbone.width).to(device)
        per_pass[name] = {steps: pass_time(backbone, head, steps, decode, device) for steps in horizons}
    logged = logged_times(args.reference_log)
    rows = []
    for config, (steps, n) in configs.items():
        rest = logged[config] - n * per_pass["reference"][steps]
        rows.append(dict(config=config, term=config.rsplit("/", 1)[1], patches=steps, passes=n,
                         reference=logged[config], rest=rest,
                         **{d: rest + n * per_pass[d][steps] for d in DECODES}))
    out = Path(args.out)
    with open(out / "decode_time.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    lines = [f"one pass of 64 windows, ms: {'patches':>7} " + " ".join(f"{m:>9}" for m in models)]
    lines += [f"{'':27}{steps:>7} " + " ".join(f"{1e3 * per_pass[m][steps]:>9.1f}" for m in models) for steps in horizons]
    lines.append(f"full score, min: {'term':>10} {'reference':>9} " + " ".join(f"{d:>9}" for d in DECODES))
    for term in score.TERMS + ("all",):
        part = [r for r in rows if term in (r["term"], "all")]
        lines.append(f"{'':17}{term:>10} " + " ".join(f"{sum(r[k] for r in part) / 60:>9.1f}"
                                                        for k in ("reference",) + DECODES))
    (out / "decode_time.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
