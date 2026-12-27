"""The configurations that make the GM-CRPS of the new run go up from 60k to 80k.

For each context, the share of each configuration in the change of the log GM-CRPS (the mean over the
97 configurations of log(CRPS 80k / CRPS 60k)), with its MASE and MSIS at both stops. Then the GM-CRPS
at each stop without the 2 configurations with the largest share. Then, for each stop, context and term
(short, medium, long), the geometric means of the MASE, the CRPS and the MSIS over the seasonal naive.

Run from the repository root: python3 reports/2026-12-23_sigreg_time_axis/scripts/crps_80k_vs_60k.py
"""
import csv
import math

REPORT = "reports/2026-12-23_sigreg_time_axis"
RUN = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k"
EVAL = f"{REPORT}/results/{RUN}/eval"
NAIVE = "paper/data/gift_eval/seasonal_naive.csv"
CRPS, MASE, MSIS = (f"eval_metrics/{c}" for c in ("mean_weighted_sum_quantile_loss", "MASE[0.5]", "MSIS"))
CONTEXTS = ("ts", "ts_c8192", "ts_c1024")
STOPS = (10, 20, 40, 60, 80)


def scores(stop, context):
    """{configuration: its row of all_results.csv}."""
    with open(f"{EVAL}/{stop}k/{context}_6d0067a1/all_results.csv") as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def shares(context):
    """The rows of one context, the largest share of the GM-CRPS change first."""
    before, after = scores(60, context), scores(80, context)
    logs = {name: math.log(float(after[name][CRPS]) / float(before[name][CRPS])) for name in before}
    total = sum(logs.values())
    rows = [{"context": context, "config": name, "crps_60k": before[name][CRPS], "crps_80k": after[name][CRPS],
             "share": round(logs[name] / total, 4), "mase_60k": before[name][MASE], "mase_80k": after[name][MASE],
             "msis_60k": before[name][MSIS], "msis_80k": after[name][MSIS]} for name in before]
    return sorted(rows, key=lambda row: -row["share"])


def naive_scores():
    """{configuration: its row of the seasonal naive}."""
    with open(NAIVE) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm(rows, column, names):
    """The geometric mean over names of the value of column over the value of the seasonal naive."""
    naive = naive_scores()
    logs = [math.log(float(rows[name][column]) / float(naive[name][column])) for name in names]
    return math.exp(sum(logs) / len(logs))


def gm_crps(stop, drop):
    """GM-CRPS at context 32,768 over the configurations with a naive value, without those of drop."""
    rows, naive = scores(stop, "ts"), naive_scores()
    return gm(rows, CRPS, [name for name in rows if name in naive and name not in drop])


def terms():
    """The rows of terms_by_stop.csv: the geometric means of each stop, context and term."""
    naive, table = naive_scores(), []
    for stop in STOPS:
        for context in CONTEXTS:
            rows = scores(stop, context)
            for term in ("short", "medium", "long"):
                names = [name for name in rows if name in naive and name.endswith(f"/{term}")]
                table.append({"stop_k": stop, "context": context, "term": term, "configs": len(names),
                              **{key: round(gm(rows, column, names), 4)
                                 for key, column in (("gm_mase", MASE), ("gm_crps", CRPS), ("gm_msis", MSIS))}})
    return table


def write(path, rows):
    """Write rows (a list of dicts) to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = [row for context in CONTEXTS for row in shares(context)]
    write(f"{REPORT}/results/crps_80k_vs_60k.csv", rows)
    write(f"{REPORT}/results/terms_by_stop.csv", terms())
    drop = [row["config"] for row in rows[:2]]
    print("The 2 configurations with the largest share at context 32,768:", ", ".join(drop))
    for stop in STOPS:
        print(f"{stop}k GM-CRPS at context 32,768: all {gm_crps(stop, ()):.4f}, without the 2 {gm_crps(stop, drop):.4f}")


if __name__ == "__main__":
    main()
