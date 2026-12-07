"""The Moirai weights of GiftEvalPretrain: the share of the draws of each source against its share of the values.

    python plot_moirai_weights.py   # needs pandas and matplotlib

A source gets ceil(rows x weight) draw slots (uni2ts lotsa_v1_weighted, as cf/gift_pretrain.py reads them from the
index), and a draw picks a slot uniformly. The diagonal is a draw in proportion to the values. Writes
moirai_weights.png.
"""

import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from plot_repetition_vs_mase import DOMAIN_OF, GRID, HUES, INK, SECONDARY

HERE = Path(__file__).parent
INDEX = Path("/home/jupyter/timestral-reproduction/timestral_repro/cf/gift_pretrain_index.json.gz")


def table() -> pd.DataFrame:
    index = json.load(gzip.open(INDEX, "rt"))["sources"]
    t = pd.DataFrame([(name, sum(b[4] + b[5] for b in s["batches"]), math.ceil(s["rows"] * s["weight"]))
                      for name, s in index.items()], columns=["source", "values", "slots"])
    t["value_share"], t["draw_share"] = t["values"] / t["values"].sum(), t["slots"] / t["slots"].sum()
    t["domain"] = [("Nature" if s.startswith(("era5_", "cmip6_")) else DOMAIN_OF[s]) for s in t["source"]]
    return t


def main() -> None:
    t = table()
    cap = t["draw_share"].max()
    fig, ax = plt.subplots(figsize=(12, 8.5), facecolor="white")
    ax.plot([1e-8, 1], [1e-8, 1], color=SECONDARY, linewidth=1, linestyle=":")
    ax.text(2e-7, 4e-7, "draws in proportion to the values", rotation=33, color=SECONDARY, fontsize=9)
    ax.axhline(cap, color=SECONDARY, linewidth=1, linestyle="--")
    capped = t[t["draw_share"] == cap]
    ax.text(1.5e-8, cap * 1.15, f"cap: {cap:.1%} of the draws for each source ({len(capped)} sources)",
            color=SECONDARY, fontsize=9)
    ax.scatter(t["value_share"], t["draw_share"], s=45, c=[HUES[d] for d in t["domain"]], edgecolor="white",
               linewidth=0.8, zorder=3)
    for prefix, text, dy in (("era5_", "ERA5, 30 years", 14), ("cmip6_", "CMIP6, 33 years", -18)):
        part = t[t["source"].str.startswith(prefix)]
        ax.annotate(text, (part["value_share"].median(), part["draw_share"].median()), xytext=(-12, dy),
                    textcoords="offset points", fontsize=10, color=INK, ha="right")
    for _, row in capped.nlargest(4, "values").iterrows():  # the 4 largest capped sources
        ax.annotate(row["source"], (row["value_share"], row["draw_share"]), xytext=(0, -16),
                    textcoords="offset points", fontsize=8, color=INK, ha="center", rotation=-25)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-8, 0.2)
    ax.set_ylim(5e-7, 0.2)
    ax.set_xlabel("share of the values of GiftEvalPretrain (log scale)", color=SECONDARY)
    ax.set_ylabel("share of the draws with the Moirai weights (log scale)", color=SECONDARY)
    ax.set_title("The Moirai weights: draws in proportion to the values, a cap for the large sources, "
                 "and ERA5 and CMIP6 almost off", color=INK, fontsize=13, loc="left")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=8, color=h) for h in HUES.values()]
    ax.legend(handles, list(HUES), title="domain", frameon=False, fontsize=10, loc="lower right")
    ax.grid(color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "moirai_weights.png", dpi=100)
    plt.close(fig)
    print(capped[["source", "value_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
