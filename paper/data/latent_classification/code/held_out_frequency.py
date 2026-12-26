"""The frequency probe on held-out datasets (paper, 2026-12-23): the probes of analyse.HELD_OUT, with the frequency in
place of the domain.

    python3 held_out_frequency.py --latents <folder of extract.py> --out <file.json> [--jobs 4]

As analyse.probe does for HELD_OUT: whole datasets on each side ("dataset_group"), the folds of the C search by
"group", seed 0, half_split. A frequency that one half misses leaves both halves (probe_split): its name is in
"dropped".
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import latent_metrics as LM  # noqa: E402
import models  # noqa: E402


def one(name, z, labels):
    return name, LM.probe_scores(z, labels["frequency"].to_numpy(), labels["dataset_group"].to_numpy(), seed=0,
                                 k=analyse.K, search_groups=labels["group"].to_numpy(), split=LM.half_split)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    data = analyse.load(args.latents)
    latent = {name: np.ascontiguousarray(data.latent(name)) for name in models.MODELS}
    done = Parallel(n_jobs=args.jobs)(delayed(one)(name, latent[name], data.labels) for name in models.MODELS)
    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"label": "frequency, held-out datasets", "windows": len(data.labels),
                               "models": dict(done)}, indent=1))
    tmp.rename(out)
    for name, result in done:
        print(name, result["classes"], result["dropped"],
              {k: round(v["accuracy"], 3) for k, v in result["probes"].items()}, flush=True)


if __name__ == "__main__":
    main()
