"""The headline numbers and the compact table of the report, from coverage.csv of coverage.py.

    python coverage_summary.py   # needs pandas. Reads ../results/coverage.csv

Prints, for the D2Z run: the passes over the corpus (values read / values held), the share of the values seen,
the same for ERA5 and CMIP6, and a Markdown table of the 8 most-read sources, the ERA5 and CMIP6 families, and
the full corpus. Writes coverage_summary.txt next to the CSV.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"


def group(t: pd.DataFrame, label: str) -> dict:
    values = t["values"].sum()
    return {"source": label, "values": values, "draw_share": t["draw_share"].sum(),
            "passes_d2z": (t["passes_d2z"] * t["values"]).sum() / values,
            "seen_d2z": (t["seen_d2z"] * t["values"]).sum() / values}


def amount(values: float) -> str:
    for unit, scale in (("B", 1e9), ("M", 1e6)):
        if values >= scale:
            return f"{values / scale:,.1f} {unit}"
    return f"{values:,.0f}"


def line(entry: dict) -> str:
    passes = f"{entry['passes_d2z']:,.2f}" if entry["passes_d2z"] < 1 else f"{entry['passes_d2z']:,.1f}"
    return (f"| {entry['source']} | {amount(entry['values'])} | {entry['draw_share'] * 100:.3g} % "
            f"| {passes} | {entry['seen_d2z']:.0%} |")


def main() -> None:
    t = pd.read_csv(RESULTS / "coverage.csv")
    climate = t[t["family"].isin(["era5", "cmip6"])]
    corpus, big = group(t, "all 152 sources"), group(climate, "ERA5 and CMIP6 together")
    out = [f"corpus: {corpus['passes_d2z']:.1f} passes, {corpus['seen_d2z']:.0%} of the values seen",
           f"ERA5 and CMIP6: {big['values'] / corpus['values']:.0%} of the values, {big['draw_share']:.1%} of the "
           f"draws, {big['passes_d2z']:.2f} passes, {big['seen_d2z']:.0%} of their values seen",
           f"most-read source: {t.loc[t['passes_d2z'].idxmax(), 'source']} "
           f"({t['passes_d2z'].max():,.1f} passes)", "",
           "| source | values | share of the draws | passes | values seen |",
           "|---|---|---|---|---|"]
    out += [line(row) for _, row in t.nlargest(8, "passes_d2z").iterrows()]
    out += [line(group(t[t["family"] == fam], f"{fam.upper()} ({len(t[t['family'] == fam])} sources)"))
            for fam in ("era5", "cmip6")]
    out.append(line(corpus))
    (RESULTS / "coverage_summary.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
