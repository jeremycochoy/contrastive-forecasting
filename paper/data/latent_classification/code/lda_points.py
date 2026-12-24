"""The LDA views of the paper (classification subsection of Results, 2026-12-23): the points of each view as a CSV.

    python3 lda_points.py --latents <folder of extract.py> --out <file.csv>

For each model of models.MODELS and each label of LABELS: latent_metrics.lda_view on the latent of the model, as
plots.lda_panel draws it in report #525. The LDA is fit on the windows of half of the series (half_split, seed 0)
and gives the points of the windows of the other half. The split reads only the labels and the groups, so each model
gets the same windows. The frequency goes in the 7 groups of analyse.FREQUENCY_GROUPS. One CSV line for each point:
model, label, window (its row in the labels of analyse.load), class, ld1, ld2, then the balanced accuracy of the view.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import latent_metrics as LM  # noqa: E402
import models  # noqa: E402

LABELS = ("domain", "frequency")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--latents", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data = analyse.load(args.latents)
    frames = []
    for name in models.MODELS:
        z = data.latent(name)
        for label in LABELS:
            rows, values = analyse.view_labels(data.labels, label)
            index = np.flatnonzero(rows)
            test, points, accuracy, dropped = LM.lda_view(z[rows], values, data.labels["group"].to_numpy()[rows])
            if dropped:
                print(f"{name}, {label}: dropped classes {dropped}", flush=True)
            frames.append(pd.DataFrame({"model": name, "label": label, "window": index[test], "class": values[test],
                                        "ld1": points[:, 0], "ld2": points[:, 1], "accuracy": accuracy}))
            print(f"{name}, {label}: {len(test)} windows, balanced accuracy {accuracy:.3f}", flush=True)
    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    pd.concat(frames).to_csv(tmp, index=False, float_format="%.5g")
    tmp.rename(out)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
