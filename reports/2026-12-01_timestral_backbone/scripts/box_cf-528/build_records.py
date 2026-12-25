"""The score records of 2 small runs of cf#513, [S64+Lrep] and [S64-muP-1.45M] (code 4f5f4dc7): the boxes cf-528e and
cf-528f of cf#528 trained and scored them (records_small_runs_brief.md of the cf#513 orchestrator, 2026-12-25).

For each run, the script reads the 12 score files of results_box/ ($CF/<run>/results_box/score_<run>_<k>k_<label>_4f5f4dc7.txt,
the labels ts, ts_c8192 and ts_c1024 = the contexts 32,768, 8,192 and 1,024). It compares each file with the summary.txt of its
eval folder (the cf-528e copy $CF/<run>/eval/ or the cf-528f copy $CF/box_cf-528f/<run>/eval/). Then it writes scores.csv and
stop_<k>k.md in the results folder of the run. The references: the scores.csv of [S64] and [S128] in the results folder.
Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better. Exit code 1 if a value is missing or the
2 copies of a score differ.
    python3 build_records.py <results folder>
"""
import csv
import re
import sys
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
SHA = "4f5f4dc7"
REF_SHA = "f2c21236"
LREP = "timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
MUP = "timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
STOPS = (10, 20, 40, 80)
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
COMMON = ("3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 "
          "values), from scratch, the EMA ramp, the latent sphere, code {sha}. The trainer ran on cf-528e GPU {gpu} (the local copy "
          "of GiftEvalPretrain). The head and the scores ran on {box}, the head on the local copy (`--data-root /workspace/gift`)")
RUNS = {
    LREP: dict(
        name="[S64+Lrep]",
        text=("the FLAGS of [S64] with `--rep-weight 1 --rep-positive constant`. L_rep has the weight 1. Its positive is the "
              "cosine 1 with no gradient, thus L_rep pushes the negatives only. Width 64 (4 heads of 16), 369,611 parameters, " +
              COMMON),
        gpu=1,
        refs=[("[S64]", "[S64] (L_rep weight 0)", S64)]),
    MUP: dict(
        name="[S64-muP-1.45M]",
        text=("the FLAGS of [S64] with `--width 128 --heads 4` (4 heads of 32) and muP from the base width 64 and 3 layers "
              "(`--mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1`: the hidden rate x 0.5, "
              "the attention scale 0.125, the init of no muP). L_rep weight 0, 1,450,315 parameters, " + COMMON),
        gpu=2,
        refs=[("[S128]", "[S128] (1.45M, 8 heads of 16, no muP)", S128), ("[S64]", "[S64] (0.37M, the base width of muP)", S64)]),
}


def parse(text):
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for x in NOISE}
    for t in TERMS:
        m = re.search(rf"^{t} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", text, re.M)
        out[t] = (float(m.group(1)), float(m.group(2)))
    return out


def box_of(run, k):
    """The box of the head and the scores of a stop: cf-528e ran the 10k head of [S64+Lrep], cf-528f the 7 others."""
    return "cf-528e" if (run, k) == (LREP, 10) else "cf-528f"


def eval_dir(run, k, label):
    base = CF / run if box_of(run, k) == "cf-528e" else CF / "box_cf-528f" / run
    return base / "eval" / f"{k}k" / f"{label}_{SHA}"


def ours(run):
    """{(k, context): scores} from the score files, each compared with the summary.txt of its eval folder."""
    out, bad = {}, 0
    for k in STOPS:
        for c, label in LABELS.items():
            f = CF / run / "results_box" / f"score_{run}_{k}k_{label}_{SHA}.txt"
            s = parse(f.read_text())
            e = parse((eval_dir(run, k, label) / "gift_eval_results" / "summary.txt").read_text())
            if s != e:
                print(f"DIFFER: {f.name} and the summary.txt of {eval_dir(run, k, label)}")
                bad += 1
            out[(k, c)] = s
    return out, bad


def reference(results, run):
    """{(k, context): scores} from the scores.csv of a reference run (score.py of f2c21236)."""
    out = {}
    with open(results / run / "scores.csv") as f:
        for r in csv.DictReader(f):
            c = {v: k for k, v in LABELS.items()}[r["decode"]]
            if r["score_sha"] != REF_SHA:
                continue
            out[(int(r["stop_k"]), c)] = {"GM-MASE": float(r["gm_mase"]), "GM-CRPS": float(r["gm_crps"]),
                                          **{t: (float(r[f"{t}_gm_mase"]), float(r[f"{t}_gm_crps"])) for t in TERMS}}
    return out


def pair(s):
    return f"{s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}"


def verdict(d, x):
    """The diff with 4 decimals (the precision of the scores) against the threshold: -0.0105 is within the noise."""
    d = round(d, 4)
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def stop_md(run, k, me, refs):
    spec = RUNS[run]
    name = spec["name"]
    head = spec["text"].format(sha=SHA, gpu=spec["gpu"], box=box_of(run, k))
    ref_names = " and ".join(short for short, _, _ in spec["refs"])
    lines = [f"**{k}k stop** of `{run}`. {name} = {head}. 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"The decodes: the Timestral decode for all runs, with train_head.py and score.py of {SHA} (D2Z 15k) for {name}, "
             f"and of {REF_SHA} for {ref_names}.", "",
             f"| Context | {name} at {k}k | " + " | ".join(f"{long} at {k}k" for _, long, _ in spec["refs"]) + " |",
             "|---|---|" + "---|" * len(spec["refs"])]
    for c in LABELS:
        lines.append(f"| {c:,} | {pair(me[(k, c)])} | " + " | ".join(pair(refs[r][(k, c)]) for _, _, r in spec["refs"]) + " |")
    lines += ["", f"{name} minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
        for short, _, r in spec["refs"]:
            for x in NOISE:
                o, v = me[(k, c)][x], refs[r][(k, c)][x]
                lines.append(f"| {c:,} | {short} at {k}k | {x} | {o:.4f} | {v:.4f} | {o - v:+.4f} | {verdict(o - v, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    rows = [(f"{name} at {k}k, {c:,}", me[(k, c)]) for c in LABELS]
    rows += [(f"{short} at {k}k, {c:,}", refs[r][(k, c)]) for short, _, r in spec["refs"] for c in LABELS]
    for n, s in rows:
        lines.append(f"| {n} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    lines += ["", f"{name} minus the reference in each term (GM-MASE / GM-CRPS):", "",
              "| Reference and context | short | medium | long |", "|---|---|---|---|"]
    for short, _, r in spec["refs"]:
        for c in LABELS:
            o, v = me[(k, c)], refs[r][(k, c)]
            lines.append(f"| {short} at {k}k, {c:,} | " +
                         " | ".join(f"{o[t][0] - v[t][0]:+.4f} / {o[t][1] - v[t][1]:+.4f}" for t in TERMS) + " |")
    other = [j for j in STOPS if j != k]
    lines += ["", f"The full-context GM-MASE / GM-CRPS of the other scored stops of {name}: " +
              ", ".join(f"{j}k {pair(me[(j, 32768)])}" for j in other) + "."]
    return "\n".join(lines) + "\n"


def write_csv(run, me, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs"] +
                   [f"{t}_gm_{x}" for t in TERMS for x in ("mase", "crps")])
        for k in STOPS:
            for c, label in LABELS.items():
                s = me[(k, c)]
                w.writerow([run, k, label, SHA, s["GM-MASE"], s["GM-CRPS"], 97] + [v for t in TERMS for v in s[t]])


def main(results):
    results = Path(results)
    refs = {r: reference(results, r) for r in (S64, S128)}
    bad = 0
    for run, spec in RUNS.items():
        me, b = ours(run)
        bad += b
        folder = results / run
        folder.mkdir(exist_ok=True)
        write_csv(run, me, folder / "scores.csv")
        for k in STOPS:
            (folder / f"stop_{k}k.md").write_text(stop_md(run, k, me, refs))
        print(f"{spec['name']}: 12 score files, {12 - b} = their eval summary.txt; scores.csv and stop_10k.md to stop_80k.md")
        for short, _, r in spec["refs"]:
            for k in STOPS:
                o, v = me[(k, 32768)], refs[r][(k, 32768)]
                terms = ", ".join(f"{t} {o[t][0] - v[t][0]:+.4f} / {o[t][1] - v[t][1]:+.4f}" for t in TERMS)
                print(f"  {k}k, 32,768: {pair(o)}; minus {short} {o['GM-MASE'] - v['GM-MASE']:+.4f} / "
                      f"{o['GM-CRPS'] - v['GM-CRPS']:+.4f} ({verdict(o['GM-MASE'] - v['GM-MASE'], 'GM-MASE')} / "
                      f"{verdict(o['GM-CRPS'] - v['GM-CRPS'], 'GM-CRPS')}); terms {terms}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
