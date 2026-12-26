"""cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the record of one stop of [L9-Fixed]. It reads the 3 score files of the stop (the elisa
copy of results/ of the box: $CF/<run>/results_box/score_<save>_<label>_756450d0.txt, labels ts, ts_c8192, ts_c1024), writes
<results>/stop_<k>k.md (the run against [L9] and [E+Lrep] at the same step and context, with the noise thresholds of the report), and puts
the 3 rows of the stop in <results>/scores.csv (the columns of the scores.csv of [L9]). The references: the scores.csv of [L9] and of
[E+Lrep] in the results folder of the report.
    python3 bk_stop_table.py <k> <results folder of the report>
"""
import csv
import glob
import os
import re
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RUN = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k"
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHA = "756450d0"
LABELS = {"ts": "32,768", "ts_c8192": "8,192", "ts_c1024": "1,024"}
NOISE = {"gm_mase": 0.0186, "gm_crps": 0.0105}
COLS = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs", "short_gm_mase", "short_gm_crps", "medium_gm_mase",
        "medium_gm_crps", "long_gm_mase", "long_gm_crps"]


def score_file(k, label):
    files = glob.glob(f"{CF}/{RUN}/results_box/score_{RUN}*_{k}k_{label}_{SHA}.txt")
    files = [f for f in files if re.fullmatch(re.escape(f"score_{RUN}") + rf"(_r\d+)?_{k}k_{label}_{SHA}\.txt", os.path.basename(f))]
    if len(files) != 1:
        raise SystemExit(f"FAIL: {len(files)} score files for {k}k {label}")
    text = open(files[0]).read()
    row = {"run": RUN, "stop_k": str(k), "decode": label, "score_sha": SHA}
    m = re.search(r"GM-MASE \((\d+) configs\): ([0-9.]+)", text)
    row["configs"], row["gm_mase"] = m.group(1), m.group(2)
    row["gm_crps"] = re.search(r"GM-CRPS \(\d+ configs\): ([0-9.]+)", text).group(1)
    for term in ("short", "medium", "long"):
        t = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", text, re.M)
        row[f"{term}_gm_mase"], row[f"{term}_gm_crps"] = t.group(1), t.group(2)
    return row, files[0], text


def reference(path, run, k):
    rows = {r["decode"]: r for r in csv.DictReader(open(path)) if r["run"] == run and r["stop_k"] == str(k)}
    return rows


def pair(r):
    return f"{float(r['gm_mase']):.4f} / {float(r['gm_crps']):.4f}" if r else "n/a"


def verdict(d, noise):
    return "better" if d <= -noise else "worse" if d >= noise else "within noise"


def main(k, results):
    k = int(k)
    rows = {label: score_file(k, label) for label in LABELS}
    if any(r[0]["configs"] != "97" for r in rows.values()):
        raise SystemExit("FAIL: a score with other than 97 configs")
    l9 = reference(f"{results}/{L9}/scores.csv", L9, k)
    el = reference(f"{results}/{EL}/scores.csv", EL, k)
    out = [f"**{k}k stop** of `{RUN}`: [L9-Fixed], the FLAGS of [L9] `{L9}` with the code 756450d0: `--mup true` is muP for the width and "
           "Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the "
           "branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
           "The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same "
           "files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code "
           "loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub "
           "stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k "
           "to 130k).", "",
           f"| Context | [L9-Fixed] at {k}k | [L9] at {k}k | [E+Lrep] at {k}k |", "|---|---|---|---|"]
    for label, ctx in LABELS.items():
        out.append(f"| {ctx} | {pair(rows[label][0])} | {pair(l9.get(label))} | {pair(el.get(label))} |")
    out += ["", "[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
            "| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for label, ctx in LABELS.items():
        for name, refs in (("[L9]", l9), ("[E+Lrep]", el)):
            ref = refs.get(label)
            if not ref:
                continue
            for col, title in (("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")):
                a, b = float(rows[label][0][col]), float(ref[col])
                out.append(f"| {ctx} | {title} | {a:.4f} | {name} | {b:.4f} | {a - b:+.4f} | {verdict(a - b, NOISE[col])} |")
    out += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    for name, refs in (("[L9-Fixed]", {lb: r[0] for lb, r in rows.items()}), ("[L9]", l9), ("[E+Lrep]", el)):
        for label, ctx in LABELS.items():
            r = refs.get(label)
            if r:
                out.append(f"| {name} at {k}k, {ctx} | " + " | ".join(
                    f"{float(r[t + '_gm_mase']):.4f} / {float(r[t + '_gm_crps']):.4f}" for t in ("short", "medium", "long")) + " |")
    out += ["", "The score files (elisa): " + ", ".join(f"`{os.path.basename(r[1])}`" for r in rows.values()) + "."]
    folder = f"{results}/{RUN}"
    os.makedirs(folder, exist_ok=True)
    open(f"{folder}/stop_{k}k.md", "w").write("\n".join(out) + "\n")
    path = f"{folder}/scores.csv"
    old = [r for r in csv.DictReader(open(path))] if os.path.exists(path) else []
    old = [r for r in old if r["stop_k"] != str(k)]
    new = sorted(old + [r[0] for r in rows.values()], key=lambda r: (int(r["stop_k"]), list(LABELS).index(r["decode"])))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(new)
    print("; ".join(f"{LABELS[lb]} {pair(r[0])} ([L9] {pair(l9.get(lb))}, [E+Lrep] {pair(el.get(lb))})" for lb, r in rows.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
