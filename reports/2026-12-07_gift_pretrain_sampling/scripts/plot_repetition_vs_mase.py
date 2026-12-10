"""How often the D2Z run saw pretraining data like each GIFT-Eval test dataset, and its GM-relative MASE there.

    python plot_repetition_vs_mase.py   # needs pandas and matplotlib. Run coverage.py first

The GIFT-Eval test datasets are not in GiftEvalPretrain. Thus a test dataset (one name and frequency) gets the
pretraining sources of the same domain and the same frequency. Its x is the passes of these sources in the D2Z run
(values read / values held, coverage.csv). Its y is the geometric mean, over its terms, of the MASE of the best D2Z
save (step 320,000, the lowest total GM-relative MASE) divided by the MASE of the seasonal naive forecast. A test
dataset with no such source sits in the grey band on the left. The domains of the sources are the GIFT-Eval labels
(Table 14 of the paper: Climate is Nature here, CloudOps and Web are Web/CloudOps). Writes repetition_vs_mase.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
SCORES = HERE.parent / "results" / "d2z_step320000_all_results.csv"
NAIVE = HERE.parent / "results" / "seasonal_naive_all_results.csv"
INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
NO_MATCH_X = 0.025
# Okabe-Ito hues, without the yellow (too light on white).
HUES = {"Econ/Fin": "#E69F00", "Energy": "#0072B2", "Healthcare": "#CC79A7", "Nature": "#009E73",
        "Sales": "#D55E00", "Transport": "#56B4E9", "Web/CloudOps": "#191919"}
DOMAINS = {
    "Transport": "BEIJING_SUBWAY_30MIN HZMETRO LOS_LOOP PEMS03 PEMS04 PEMS07 PEMS08 PEMS_BAY Q-TRAFFIC SHMETRO "
                 "largest_2017 largest_2018 largest_2019 largest_2020 largest_2021 pedestrian_counts covid_mobility "
                 "rideshare_with_missing taxi_30min traffic_hourly traffic_weekly uber_tlc_daily uber_tlc_hourly "
                 "vehicle_trips_with_missing",
    "Web/CloudOps": "alibaba_cluster_trace_2018 azure_vm_traces_2017 borg_cluster_data_2011 "
                    "extended_web_traffic_with_missing kaggle_web_traffic_weekly wiki-rolling_nips",
    "Energy": "australian_electricity_demand bdg-2_bear bdg-2_fox bdg-2_panther bdg-2_rat borealis buildings_900k bull "
              "cockatoo covid19_energy elecdemand elf gfc12_load gfc14_load gfc17_load hog ideal kdd2022 lcl "
              "london_smart_meters_with_missing pdb residential_load_power residential_pv_power sceaux smart "
              "solar_power spain wind_farms_with_missing wind_power",
    "Nature": "beijing_air_quality china_air_quality oikolab_weather subseasonal subseasonal_precip "
              "sunspot_with_missing weather",
    "Healthcare": "cdc_fluview_ilinet cdc_fluview_who_nrevss project_tycho",
    "Econ/Fin": "bitcoin_with_missing cif_2016_12 cif_2016_6 fred_md godaddy m1_monthly m1_quarterly m1_yearly "
                "monash_m3_monthly monash_m3_other monash_m3_quarterly monash_m3_yearly nn5_daily_with_missing "
                "nn5_weekly tourism_monthly tourism_quarterly tourism_yearly",
    "Sales": "favorita_sales favorita_transactions m5",
}
DOMAIN_OF = {name: domain for domain, names in DOMAINS.items() for name in names.split()}


def freq(code: str) -> str:
    """One code per frequency: W-SUN is W, MS is M, Q-DEC is Q, A-DEC and Y are A."""
    base = code.split("-")[0]
    return {"MS": "M", "Y": "A"}.get(base, base)


def sources() -> pd.DataFrame:
    import gzip
    import json
    index = json.load(gzip.open("/home/jupyter/timestral-reproduction/timestral_repro/cf/gift_pretrain_index.json.gz",
                                "rt"))["sources"]
    table = pd.read_csv(HERE.parent / "results" / "coverage.csv")
    table["domain"] = [("Nature" if s.startswith(("era5_", "cmip6_")) else DOMAIN_OF[s]) for s in table["source"]]
    table["freq"] = [freq(index[s]["freq"]) for s in table["source"]]
    table["read"] = table["passes_d2z"] * table["values"]
    return table


def test_scores() -> pd.DataFrame:
    """One row per test dataset and frequency: its domain and the GM over its terms of MASE / seasonal naive MASE."""
    col = "eval_metrics/MASE[0.5]"
    model = pd.read_csv(SCORES).set_index("dataset")
    naive = pd.read_csv(NAIVE).set_index("dataset")
    rel = (model[col] / naive.loc[model.index, col]).rename("rel").to_frame()
    rel["domain"] = model["domain"]
    parts = rel.index.str.split("/")
    rel["name"], rel["freq"] = parts.str[0], [freq(p[1]) for p in parts]
    return rel.groupby(["name", "freq", "domain"])["rel"].apply(lambda r: float(np.exp(np.log(r).mean()))).reset_index()


def points() -> pd.DataFrame:
    src, test = sources(), test_scores()
    groups = src.groupby(["domain", "freq"]).agg(read=("read", "sum"), values=("values", "sum"))
    groups["passes"] = groups["read"] / groups["values"]
    test["passes"] = [groups["passes"].get((d, f), np.nan) for d, f in zip(test["domain"], test["freq"])]
    return test


def labels(rows: pd.DataFrame, xs: list) -> list:
    """`(x, y, text)` of the labels: points at the same x and within 0.012 in y share one label."""
    out = []
    for x, (_, p) in sorted(zip(xs, rows.iterrows()), key=lambda item: (item[0], item[1][1]["rel"])):
        text = f"{p['name']}/{p['freq']}"
        if out and out[-1][0] == x and abs(out[-1][1] - p["rel"]) < 0.012:
            out[-1] = (x, out[-1][1], f"{out[-1][2]}, {text}")
        else:
            out.append((x, p["rel"], text))
    return out


def draw(ax, rows: pd.DataFrame, xs: list) -> None:
    for x, (_, p) in zip(xs, rows.iterrows()):
        ax.scatter(x, p["rel"], s=70, color=HUES[p["domain"]], edgecolor="white", linewidth=1, zorder=3)
    for x, y, text in labels(rows, xs):
        ax.annotate(text, (x, y), xytext=(6, 2), textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(1.0, color=SECONDARY, linewidth=1, linestyle=":")
    ax.grid(color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    pts = points()
    matched, alone = pts.dropna(subset=["passes"]), pts[pts["passes"].isna()].sort_values("rel")
    fig, (left, ax) = plt.subplots(1, 2, figsize=(17, 9), facecolor="white", sharey=True, width_ratios=(1.5, 3.2))
    draw(left, alone, [0.08 + 0.5 * (i % 3) for i in range(len(alone))])  # 3 columns, so that close labels part
    left.set_xlim(0, 1.6)
    left.set_xticks([])
    left.set_xlabel("3 columns, only to separate the labels", color=SECONDARY)
    left.set_title("No pretraining source of the\nsame domain and frequency", color=INK, fontsize=11, loc="left")
    left.set_ylabel("GM-relative MASE of the D2Z save of step 320,000 (lower is better)", color=SECONDARY)
    draw(ax, matched, list(matched["passes"]))
    ax.axvline(1.0, color=SECONDARY, linewidth=1, linestyle=":")
    ax.text(1.06, 1.37, "each value seen once on average", color=SECONDARY, fontsize=9, va="top")
    ax.text(700, 1.0, "seasonal naive", color=SECONDARY, fontsize=9, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1000)
    ax.set_xticks([0.1, 1, 10, 100, 512])
    ax.set_xticklabels(["0.1", "1", "10", "100", "512"])
    ax.set_xlabel("passes over the pretraining sources of the same domain and frequency in the D2Z run "
                  "(values read / values held, log scale)", color=SECONDARY)
    rho = matched["passes"].rank().corr(matched["rel"].rank())
    ax.set_title(f"Test datasets with a matching pretraining source ({len(matched)})", color=INK, fontsize=11,
                 loc="left")
    ax.text(0.02, 0.02, f"Spearman correlation {rho:+.2f}", color=INK, fontsize=10, transform=ax.transAxes)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=9, color=h) for h in HUES.values()]
    ax.legend(handles, list(HUES), title="domain", frameon=False, fontsize=10, loc="upper right")
    fig.suptitle("GIFT-Eval test datasets: how often the D2Z run saw similar pretraining data, and its score there",
                 color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(HERE.parent / "plots" / "repetition_vs_mase.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
