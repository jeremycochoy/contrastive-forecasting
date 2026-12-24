"""Collect the step-4 scores of #486: the selected head at each stop of each run.

Step 4 trains the selected head of the search on each stop (checkpoint) of a
run of #482 and scores it on the 97 configs (run_step4.sh). The head is
VARIATION, head seed SEED, 30,000 steps. Reads one or more step-4 folders (the
STEP4 folder of run_step4.sh). For each run folder and stop:
  <run>/results/score_<tag>.txt           the GM-MASE of the eval, 4 decimals
  <run>/heads/<tag>/gift/all_results.csv  one row for each config
with <tag> = <run>_bb<k>k_h30k_<VARIATION>_s<SEED>.

Writes into the report folder:
  results/step4_scores.csv            one row for each run and stop with a
                                      score file: series, run, stop_k,
                                      gm_mase, gm_crps (6 decimals), configs
  results/step4_per_config/<run>.csv  stop_k, config, mase (MASE[0.5]) and
                                      crps (mean_weighted_sum_quantile_loss):
                                      the 97 rows of each scored stop
gm_mase and gm_crps come from all_results.csv with scores() of
compile_trial.py, the function of compile_search.py. The series is the name of
the run in results/gm_crps.csv of #482 (the attention head), so the two files
join on it. A run or a stop with no score file is not in the outputs: later
batches come in.

The source of a stop. The box copy (step4box) also holds copies of the 8 elisa
score files of step4b (sync_extra_scores.sh), with no head folder. So a stop
takes its score file and its eval table from the one folder that has its head
folder <run>/heads/<tag>/. A score file with no head folder next to it is a
copy: it must have the bytes of the score file of the source. A head folder
with no score file (the 3 stopped data ablations) gives no line.

The script stops with an error, with the name, when:
  - the GM-MASE does not round to the value of the score file (4 decimals)
  - the configs are not the 97 configs of the attention head
  - a score file has another head (variation, seed or steps)
  - two folders have the head folder of the same run and stop (two sources)
  - no folder has the head folder of a score file (no source)
  - a copy does not have the bytes of the score file of its source

Usage:  python3 collect_step4.py --out <report folder> <step-4 folder> ...
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO), str(HERE)]

from compile_trial import CONFIGS, CONTROL, scores  # noqa: E402
from src.gift_scores import CRPS_COLUMN, MASE_COLUMN, read_column  # noqa: E402

VARIATION = "b8_w1280_layer_k3_c25_lr5_warm1000_cosine"
SEED = "20260722"
HEAD_STEPS = "30k"
ATTENTION_TABLE = REPO / "reports/2026-11-27_paper_ablations/results/gm_crps.csv"
SCORE = re.compile(r"score_(?P<run>.+)_bb(?P<k>\d+)k_h(?P<steps>\d+k)_"
                   r"(?P<variation>.+)_s(?P<seed>\d+)\.txt")
ROUND = 0.5e-4  # half of the last digit of a score file


def series_names():
    """{run: series} of results/gm_crps.csv of #482."""
    with open(ATTENTION_TABLE) as f:
        return {r["run"]: r["series"] for r in csv.DictReader(f)}


def scored_stops(folders, variation=VARIATION):
    """``(run, stop k, score file, gift folder)`` of each stop of the head
    ``variation``, from its source: the one folder with the head folder of
    the stop."""
    sources, copies = {}, {}
    for folder in map(Path, folders):
        for path in sorted(folder.glob("*/results/score_*.txt")):
            run = path.parent.parent.name
            name = SCORE.fullmatch(path.name)
            if name is None or name["run"] != run:
                raise SystemExit(f"{path}: not a score file of {run}")
            head = (name["steps"], name["variation"], name["seed"])
            if head != (HEAD_STEPS, variation, SEED):
                raise SystemExit(f"{path}: the head is not h{HEAD_STEPS}_"
                                 f"{variation}_s{SEED}")
            key = (run, int(name["k"]))
            tag = path.name[len("score_"):-len(".txt")]
            heads = path.parent.parent / "heads" / tag
            if not heads.is_dir():
                copies.setdefault(key, []).append(path)
            elif key in sources:
                raise SystemExit(f"two sources of {run} at {key[1]}k: "
                                 f"{sources[key][0]} and {path}")
            else:
                sources[key] = (path, heads / "gift")
    for (run, k), paths in sorted(copies.items()):
        if (run, k) not in sources:
            raise SystemExit(f"no source of {run} at {k}k: no folder has its "
                             f"head folder ({paths[0]})")
        for path in paths:
            if path.read_bytes() != sources[run, k][0].read_bytes():
                raise SystemExit(f"{path}: not the score file of its source "
                                 f"{sources[run, k][0]}")
    return [(run, k, *sources[run, k]) for run, k in sorted(sources)]


def stop_line(series, run, k, score, gift, configs):
    """The line of one scored stop, after the checks."""
    table = gift / "all_results.csv"
    if not table.is_file():
        raise SystemExit(f"{score}: no {table}")
    if read_column(table, MASE_COLUMN).keys() != configs:
        raise SystemExit(f"{table}: not the {CONFIGS} configs of the "
                         f"attention head")
    line = scores(gift)
    written = float(score.read_text().split()[0])
    if abs(line["gm_mase"] - written) > ROUND:
        raise SystemExit(f"{run} {k}k: GM-MASE {line['gm_mase']:.6f}, the "
                         f"score file has {written}")
    return {"series": series.get(run, run), "run": run, "stop_k": k,
            "gm_mase": f"{line['gm_mase']:.6f}",
            "gm_crps": f"{line['gm_crps']:.6f}", "configs": line["configs"]}


def config_rows(k, gift):
    """``[stop_k, config, mase, crps]`` of each config of one stop."""
    table = gift / "all_results.csv"
    mase, crps = (read_column(table, c) for c in (MASE_COLUMN, CRPS_COLUMN))
    return [[k, c, mase[c], crps[c]] for c in sorted(mase)]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def collect_step4(folders, out):
    configs = read_column(CONTROL / "gift" / "all_results.csv",
                          MASE_COLUMN).keys()
    series, lines, per_run = series_names(), [], {}
    stops = scored_stops(folders)
    for folder in map(Path, folders):
        print(f"{folder}: the source of "
              f"{sum(s.parents[2] == folder for _, _, s, _ in stops)} stops")
    for run, k, score, gift in stops:
        lines.append(stop_line(series, run, k, score, gift, configs))
        per_run.setdefault(run, []).extend(config_rows(k, gift))
    results = Path(out) / "results"
    columns = ["series", "run", "stop_k", "gm_mase", "gm_crps", "configs"]
    write_csv(results / "step4_scores.csv", columns,
              [[line[c] for c in columns] for line in lines])
    for run, rows in per_run.items():
        write_csv(results / "step4_per_config" / f"{run}.csv",
                  ["stop_k", "config", "mase", "crps"], rows)
    for run, rows in per_run.items():
        stops = sorted({row[0] for row in rows})
        print(f"{series.get(run, run)}: {len(stops)} stops "
              f"{' '.join(f'{k}k' for k in stops)}")
    print(f"{len(lines)} stops of {len(per_run)} runs -> "
          f"{results / 'step4_scores.csv'} and {results / 'step4_per_config'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="the report folder")
    p.add_argument("folders", nargs="+", help="the step-4 folders")
    a = p.parse_args(argv)
    collect_step4(a.folders, a.out)


if __name__ == "__main__":
    main()
