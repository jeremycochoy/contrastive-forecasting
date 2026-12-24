"""Steps for one pass of every GiftEvalPretrain source under 4 source weightings (window 8,192, 204 rows a step).

    python weighting_steps.py   # needs numpy. Reads the index of timestral_repro and gift_row_lengths.npz

A pass is the mean count of visits of a value (values read / values held), with the sampler of coverage.py.
Weightings: the Moirai weights (the sampler now), the same weight for each of the 152 sources, the same weight for
each family (ERA5 and CMIP6 count as 1 each), and a weight in proportion to the size of each family (its values
over the values that one draw of it reads, so that each source gets the same passes).
Writes ../results/weighting_steps.txt.
"""

import gzip
import json
import math

import numpy as np

from coverage import HERE, INDEX, caps, family

STEPS, WINDOW, REAL_ROWS = 332_000, 8192, 204


def families(index: dict) -> dict:
    result = {}
    for name, source in index.items():
        entry = result.setdefault(family(name), {"slots": 0, "members": [], "uniform": source["uniform"],
                                                 "dims": (source["target_dim"], source["cov_dim"])})
        entry["slots"] += math.ceil(source["rows"] * source["weight"])
        entry["members"].append(name)
    return result


def windows_per_draw(f: dict) -> float:
    """The mean count of windows (variates) that one draw of family f cuts."""
    return sum((1 + c) / 2 for c in caps(f["dims"]) if c)


def read_per_draw(f: dict, lengths) -> dict:
    """The mean count of values that one draw of family f reads from each of its sources."""
    rows = sum(len(lengths[m]) for m in f["members"])
    total_length = sum(int(lengths[m].sum()) for m in f["members"])
    out = {}
    for m in f["members"]:
        row_lengths = lengths[m]
        p_row = np.full(len(row_lengths), 1 / rows) if f["uniform"] else row_lengths / total_length
        out[m] = (p_row * windows_per_draw(f) * np.minimum(row_lengths, WINDOW)).sum()
    return out


def values_held(f: dict, lengths) -> dict:
    return {m: int(lengths[m].sum()) * sum(f["dims"]) for m in f["members"]}


def passes(fams: dict, prob: dict, lengths) -> dict:
    """Mean visits of a value of each source in STEPS steps, when family k gets the share prob[k] of the draws."""
    mean_windows = sum(prob[k] * windows_per_draw(f) for k, f in fams.items())
    out = {}
    for k, f in fams.items():
        draws = STEPS * REAL_ROWS / mean_windows * prob[k]
        held = values_held(f, lengths)
        for m, read in read_per_draw(f, lengths).items():
            out[m] = draws * read / held[m]
    return out


def size_weights(fams: dict, lengths) -> dict:
    """Draw shares in proportion to the values of each family over the values that one draw of it reads."""
    raw = {k: sum(values_held(f, lengths).values()) / sum(read_per_draw(f, lengths).values()) for k, f in fams.items()}
    total = sum(raw.values())
    return {k: value / total for k, value in raw.items()}


def main() -> None:
    index = json.load(gzip.open(INDEX, "rt"))["sources"]
    lengths = np.load(HERE / "gift_row_lengths.npz")
    fams = families(index)
    total_slots = sum(f["slots"] for f in fams.values())
    schemes = {"Moirai weights (now)": {k: f["slots"] / total_slots for k, f in fams.items()},
               "same weight for each of the 152 sources": {k: len(f["members"]) / len(index) for k, f in fams.items()},
               f"same weight for each of the {len(fams)} families": {k: 1 / len(fams) for k in fams},
               "in proportion to the size of each family": size_weights(fams, lengths)}
    lines = ["weighting | steps for 1 pass of every source | most-read sources after 332,000 steps (passes)"]
    for label, prob in schemes.items():
        result = passes(fams, prob, lengths)
        slowest, largest = min(result, key=result.get), max(result, key=result.get)
        tied = [name for name in result if result[name] >= 0.999 * result[largest]]  # equal to 0.1 %
        most_read = "every source" if len(tied) == len(result) else ", ".join(tied)
        lines.append(f"{label} | {STEPS / result[slowest]:,.0f} | {most_read} ({result[largest]:,.1f})")
    (HERE.parent / "results" / "weighting_steps.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
