# cf#513, 2026-12-23: ax_stop_table.py of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
"""The table of one stop of a row of the ablation on cf-513az (cf#513, run_ablation_brief.md): aw_stop_table.py of box_aw for the rows of
rows_az.tsv. The brief: "Each stop_<k>k.md compares the row at the same step with its reference ([E+Lrep] or blue with the sphere) at
the 3 contexts." The references:
  - [E+Lrep] = `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (the L_align rows),
  - blue with the sphere = `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (the contrastive rows).
The scores: summary.txt of the Timestral decode (labels ts, ts_c8192, ts_c1024) in the elisa folder $CF/<run>/ (the pullers of the
boxes), all with score.py of f2c21236. Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 az_stop_table.py <row or extra id> <k> <sha8 of the score code> [--md <stop_<k>k.md>] [--csv <scores.csv>]
An extra head job (extra_heads_az.tsv, for example BN: blue with the sphere and no representation pair, trained on cf-513av) compares
with its reference in the same way.
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
W = CF / "runner" / "box_az"
REF_SHA = "f2c21236"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
REFS = {"EL": ("[E+Lrep]", EL), "BS": ("blue with the sphere", BS)}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
STOPS = (10, 20, 40, 60, 80, 130)


def ours(run, label, k, sha):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
    if not p.is_file():
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def fmt(s):
    return "n/a" if s is None else f"{s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}"


def verdict(d, x):
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("row")
    p.add_argument("k", type=int)
    p.add_argument("sha")
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k, sha = a.k, a.sha
    rows = {r[0]: r for r in (ln.rstrip("\n").split("\t") for ln in open(W / "rows_az.tsv") if ln.strip() and not ln.startswith("#"))}
    extra = {r[0]: r for r in (ln.rstrip("\n").split("\t") for ln in open(W / "extra_heads_az.tsv") if ln.strip() and not ln.startswith("#"))}
    if a.row in rows:
        _, suffix, refn, change = rows[a.row]
        ref_name, ref = REFS[refn]
        run = ref + suffix
        what, label = f"row {a.row} of the ablation", f"Row {a.row}"
    else:   # an extra head job (extra_heads_az.tsv): its own run name
        _, run, refn, _, change = extra[a.row][:5]
        ref_name, ref = REFS[refn]
        what, label = f"[{a.row}] (an extra head job of the shared queue)", f"[{a.row}]"
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    rf = {c: ours(ref, LABELS[c], k, REF_SHA) for c in LABELS}
    lines = [f"**{k}k stop** of `{run}`: {what}, the FLAGS of {ref_name} `{ref}` with one change: "
             f"`{change.replace(' -rep-positive', '').split(' (')[0]}`" + (" (and no `--rep-positive`)" if "-rep-positive" in change else "") +
             ". 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"The decodes: the Timestral decode with score.py of {sha} for this run, and with score.py of {REF_SHA} for the "
             "reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.", "",
             f"| Context | {label} at {k}k | {ref_name} at {k}k |", "|---|---|---|"]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | {fmt(rf[c])} |")
    lines += ["", f"{label} minus {ref_name} at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, "
              "0.0105 GM-CRPS.", "", "| Context | Score | Row | Reference | Diff | Verdict |", "|---|---|---|---|---|---|"]
    for c in LABELS:
        if rf[c] is None:
            continue
        for x in NOISE:
            d = me[c][x] - rf[c][x]
            lines.append(f"| {c:,} | {x} | {me[c][x]:.4f} | {rf[c][x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    for name, s in [(f"{label} at {k}k, {c:,}", me[c]) for c in LABELS] + [(f"{ref_name} at {k}k, {c:,}", rf[c]) for c in LABELS]:
        if s is not None:
            lines.append(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    other = [(j, ours(run, LABELS[32768], j, sha)) for j in STOPS if j != k]
    other = [(j, s) for j, s in other if s is not None]
    if other:
        lines += ["", f"The full-context GM-MASE / GM-CRPS of the other scored stops of {label}: " +
                  ", ".join(f"{j}k {s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}" for j, s in other) + "."]
    out_text = "\n".join(lines) + "\n"
    print(out_text, end="")
    if a.md:
        Path(a.md).write_text(out_text)
    if a.csv:
        path = Path(a.csv)
        old = list(csv.DictReader(path.open())) if path.is_file() else []
        fields = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs"] + \
                 [f"{t}_gm_{x}" for t in TERMS for x in ("mase", "crps")]
        keep = [r for r in old if not (r["run"] == run and int(r["stop_k"]) == k)]
        new = [{"run": run, "stop_k": k, "decode": LABELS[c], "score_sha": sha, "gm_mase": me[c]["GM-MASE"],
                "gm_crps": me[c]["GM-CRPS"], "configs": 97,
                **{f"{t}_gm_{x}": me[c][t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}} for c in LABELS]
        order = ["ts", "ts_c8192", "ts_c1024"]
        rows_out = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), order.index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)


if __name__ == "__main__":
    main()
