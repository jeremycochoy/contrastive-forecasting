"""The fp32 check of ab04_instnorm (#486, step 4): its heads with a fp32 pass against the fp16 heads.

Each of the 8 step-4 heads of ab04_instnorm (instance normalization) skipped
the batches of the same 83 steps of 30,000 (a NaN or Inf loss,
results/step4_skip_steps.csv). Its GM-CRPS verdict "better" passes the
threshold by 0.0011 only (results/step4_verdicts.csv). The check trains the 8
heads again on a fp32 pass: the variation VARIATION_fp32 of make_jobs.py, with
the same head, head seed, steps and stream. Only the precision of the
backbone pass changes.

For each metric (GM-MASE, GM-CRPS) and each stop of ab04, one line:
  - fp16: the score of the step-4 head (results/step4_scores.csv).
  - fp32: the score of the fp32 head, with the functions and the checks of
    collect_step4.py (the 97 configs of the attention head, the GM-MASE of
    the score file).
  - fp32_minus_fp16, and head_seed_noise: the head-seed noise of the selected
    head itself, the standard deviation of the scores of its head seeds in
    results/search_scores.csv (the "±" of the Annex of the report). The script
    computes it from this file and writes it with 6 decimals (on 2026-12-01:
    0.001290 GM-MASE, 0.000554 GM-CRPS). head_seed_noise_source gives the
    file, the head and its seeds. It is not the margin of the selection rule
    (0.0012 GM-CRPS): that is the head-seed noise of the 4-block head.
    above_noise is "yes" when the absolute difference is above this noise.
  - skipped_fp16: the skipped batches of the fp16 head
    (results/step4_skip_steps.csv, 0 for a head with no line). skipped_fp32:
    those of the fp32 head, from the train logs of the fp32 folder
    (read_log() of step4_skips.py).
  - verdict_fp16, margin_fp16, verdict_fp32 and margin_fp32: the verdict of
    the run by the rule of #482 and its margin (rule_row() of
    step4_verdicts.py), with the fp16 and with the fp32 scores. Both use the
    two references of results/step4_scores.csv (fp16 heads) and their noise
    (0.0186 GM-MASE, 0.0105 GM-CRPS). Each metric has one verdict, so its
    lines repeat it.
  - fp32_missing_stops: the stops of ab04 with no fp32 score (--allow-missing),
    empty when all stops have one. When one of them is at 50k or later,
    verdict_fp32 is "partial" with no margin: the rule of #482 for a row with
    no 166k score (no effect stated). A missing 10k or 25k stop is not in the
    rule, so the verdict stays.

The script stops with an error, with the names, when:
  - a stop of ab04 has no fp32 score (--allow-missing: the lines of the
    scored stops only, and fp32_missing_stops names the other stops)
  - no train log of the fp32 folder trains a scored fp32 head
  - verdict_fp16 or margin_fp16 is not that of results/step4_verdicts.csv.

Inputs: the fp32 folder (the STEP4 folder of run_step4.sh with
VARIATION=<the selected head>_fp32), and results/step4_scores.csv,
step4_skip_steps.csv, step4_verdicts.csv and search_scores.csv of the report
folder. Output: results/step4_fp32.csv.

Usage: python3 step4_fp32.py [--out <report folder>] [--allow-missing] <fp32 folder>
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_step4  # noqa: E402  (it puts the repository on the path)
import step4_skips  # noqa: E402
import step4_verdicts  # noqa: E402
from src.gift_scores import MASE_COLUMN, read_column  # noqa: E402
from step4_noise import METRICS, references  # noqa: E402

RUN = "g166b_w320e6f6_ab04_instnorm"
SELECTED = collect_step4.VARIATION
VARIATION = SELECTED + "_fp32"
HEAD = f"_h{collect_step4.HEAD_STEPS}_{VARIATION}_s{collect_step4.SEED}"
COLUMNS = ["metric", "stop_k", "fp16", "fp32", "fp32_minus_fp16",
           "head_seed_noise", "above_noise", "skipped_fp16", "skipped_fp32",
           "verdict_fp16", "margin_fp16", "verdict_fp32", "margin_fp32",
           "fp32_missing_stops", "head_seed_noise_source"]


def head_seed_noise(path, variation=SELECTED):
    """({metric: the standard deviation of the scores of the head seeds of
    ``variation``} in search_scores.csv, the source of these values)."""
    path = Path(path)
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["variation"] == variation]
    if len(rows) < 2:
        raise SystemExit(f"{path}: {len(rows)} head seed of {variation}")
    noise = {m: statistics.stdev(float(r[m]) for r in rows) for m in METRICS}
    seeds = " ".join(r["seed"] for r in rows)
    return noise, (f"{path.parent.name}/{path.name}: the standard deviation of "
                   f"the {len(rows)} head seeds of {variation} ({seeds})")


def fp16_scores(path):
    """{stop k: {metric: score}} of RUN in step4_scores.csv."""
    with open(path) as f:
        return {int(r["stop_k"]): {m: float(r[m]) for m in METRICS}
                for r in csv.DictReader(f) if r["run"] == RUN}


def fp32_scores(folder):
    """{stop k: {metric: score}} of the fp32 heads of RUN, with the checks of
    collect_step4.py."""
    configs = read_column(collect_step4.CONTROL / "gift" / "all_results.csv",
                          MASE_COLUMN).keys()
    out = {}
    for run, k, score, gift in collect_step4.scored_stops([folder], VARIATION):
        if run == RUN:
            line = collect_step4.stop_line({}, run, k, score, gift, configs)
            out[k] = {m: float(line[m]) for m in METRICS}
    return out


def fp16_skips(path):
    """{stop k: skipped batches} of the fp16 heads of RUN."""
    with open(path) as f:
        return {int(r["stop_k"]): int(r["skipped_batches"])
                for r in csv.DictReader(f) if r["run"] == RUN}


def fp32_skips(folder, stops):
    """{stop k: the skipped steps of its fp32 head}, from the train logs of
    the fp32 folder. A step that two starts or two logs give is one step."""
    trained, steps = set(), {}
    for log in sorted((Path(folder) / RUN / "logs").glob("train_*.log")):
        k_trained, heads, _, _ = step4_skips.read_log(log)
        trained |= k_trained
        for tag, skipped in heads.items():
            if not tag.endswith(HEAD):
                raise SystemExit(f"{log}: the head {tag} is not a head {HEAD}")
            steps.setdefault(step4_skips.stop_of(tag), set()).update(skipped)
    missing = sorted(set(stops) - trained)
    if missing:
        raise SystemExit(f"{folder}: no train log of {RUN} trains the fp32 "
                         f"heads of {', '.join(f'{k}k' for k in missing)}")
    return {k: steps.get(k, set()) for k in stops}


def verdict_of(scores_path, metric, values):
    """The line of step4_verdicts.py of RUN with ``values`` ({stop k: score})
    in place of its scores, against the references of ``scores_path``."""
    refs = {line["stop_k"]: line for line in references(scores_path, metric)}
    level, stops = step4_verdicts.RULE.noise(list(refs.values()))
    row = step4_verdicts.row_of(RUN)
    lines = [dict(row=row, stop_k=k, value=v, ref=refs.get(k, {}).get("ref"),
                  ref2=refs.get(k, {}).get("ref2")) for k, v in sorted(values.items())]
    return step4_verdicts.rule_row(lines, level, stops, metric, RUN, row)


def check_fp16(path, metric, line):
    """Stop when the fp16 verdict is not that of step4_verdicts.csv."""
    with open(path) as f:
        (old,) = [r for r in csv.DictReader(f) if r["metric"] == metric
                  and r["row"] == str(step4_verdicts.row_of(RUN))]
    for column in ("verdict", "margin"):
        if line[column] != old[column]:
            raise SystemExit(f"{metric}: fp16 {column} {line[column]}, "
                             f"step4_verdicts.csv has {old[column]}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--allow-missing", action="store_true",
                   help="write the lines of the stops with a fp32 score only")
    p.add_argument("folder", type=Path, help="the fp32 folder")
    a = p.parse_args(argv)
    results = a.out / "results"
    scores = results / "step4_scores.csv"
    fp16, fp32 = fp16_scores(scores), fp32_scores(a.folder)
    if not fp16:
        raise SystemExit(f"{scores}: no line of {RUN}")
    if not fp32:
        raise SystemExit(f"{a.folder}: no fp32 score of {RUN}")
    extra = sorted(set(fp32) - set(fp16))
    if extra:
        raise SystemExit(f"{RUN}: fp32 scores at {extra}, no fp16 score there")
    missing = sorted(set(fp16) - set(fp32))
    if missing and not a.allow_missing:
        raise SystemExit(f"{RUN}: no fp32 score at "
                         f"{', '.join(f'{k}k' for k in missing)}")
    stops = sorted(fp32)
    # A missing stop of the rule (from 50k on) gives "partial", as a missing
    # 166k score does in #482: no effect stated.
    late = [k for k in missing if k >= step4_verdicts.RULE.FROM_STOP]
    noise, source = head_seed_noise(results / "search_scores.csv")
    skips16 = fp16_skips(results / "step4_skip_steps.csv")
    skips32 = fp32_skips(a.folder, stops)
    out = []
    for metric in METRICS:
        v16 = verdict_of(scores, metric, {k: v[metric] for k, v in fp16.items()})
        check_fp16(results / "step4_verdicts.csv", metric, v16)
        v32 = verdict_of(scores, metric, {k: fp32[k][metric] for k in stops})
        if late:
            v32 = dict(v32, verdict="partial", margin="")
        for k in stops:
            diff = fp32[k][metric] - fp16[k][metric]
            out.append(dict(
                metric=metric, stop_k=k, fp16=f"{fp16[k][metric]:.6f}",
                fp32=f"{fp32[k][metric]:.6f}", fp32_minus_fp16=f"{diff:+.6f}",
                head_seed_noise=f"{noise[metric]:.6f}",
                above_noise="yes" if abs(diff) > noise[metric] else "no",
                skipped_fp16=skips16.get(k, 0), skipped_fp32=len(skips32[k]),
                verdict_fp16=v16["verdict"], margin_fp16=v16["margin"],
                verdict_fp32=v32["verdict"], margin_fp32=v32["margin"],
                fp32_missing_stops=" ".join(f"{k}k" for k in missing),
                head_seed_noise_source=source))
        mine = [l for l in out if l["metric"] == metric]
        diffs = [float(l["fp32_minus_fp16"]) for l in mine]
        print(f"{metric}: fp32 - fp16 from {min(diffs):+.4f} to {max(diffs):+.4f}, "
              f"above the head-seed noise {noise[metric]:.6f} at "
              f"{sum(l['above_noise'] == 'yes' for l in mine)} of {len(mine)} stops. "
              f"Verdict fp16: {v16['verdict']} ({v16['margin']}), "
              f"fp32: {v32['verdict']} ({v32['margin']})")
    print(f"head-seed noise: {source}")
    print(f"skipped batches, fp16: {[skips16.get(k, 0) for k in stops]}, "
          f"fp32: {[len(skips32[k]) for k in stops]} (stops {stops})")
    if missing:
        print(f"no fp32 score at {', '.join(f'{k}k' for k in missing)}: "
              + ("the fp32 verdict is partial" if late else
                 f"the fp32 verdict has all its stops from "
                 f"{step4_verdicts.RULE.FROM_STOP}k on"))
    path = results / "step4_fp32.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
