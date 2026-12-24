"""One table of the switch evidence of cf#513 round 5 (the switch of runs 5 and 6 to the fast code 0ea3a758): for each
switch folder (results/speed/switch/run<n>_<k>k/ of the report), the parity at 256 rows (parity_update.py --compare),
the benchmark in turns (bench.jsonl), the peaks of the processes (gpu_peak_probe.py) and the first steps after the
resume (resume_steps.py). It writes a TSV and prints it.
    python3 switch_summary.py <switch folder> [<switch folder> ...] --out switch_summary.tsv
"""
import argparse
import json
import re
from pathlib import Path


def grab(path, pattern, cast=float):
    """The first group of the first match of pattern in the file, else None."""
    if not path.exists():
        return None
    m = re.search(pattern, path.read_text())
    return cast(m.group(1)) if m else None


def peak(path):
    return json.loads(path.read_text())["peak_mib"] if path.exists() else None


def row(folder):
    f = Path(folder)
    r = {"switch": f.name}
    sw = dict(line.split(" ", 1) for line in (f / "switch.txt").read_text().splitlines() if " " in line)
    r["switch_step"] = sw.get("switch_step")
    r["save"] = Path(sw.get("switch_save", "")).name
    for pair, key in (("old_bf16_new", "new_vs_old_bf16"), ("old_fp32_old_bf16", "bf16_rounding"),
                      ("old_fp32_new", "new_vs_fp32")):
        c = f / f"compare_{pair}.txt"
        r[f"grad_{key}"] = grab(c, r"all together \|b - a\| / \|a\| = ([0-9.e+-]+)")
        r[f"update_{key}"] = grab(c, r"\|update b - update a\| / \|update a\| = ([0-9.e+-]+)")
        r[f"loss_{key}"] = grab(c, r"\nloss +[0-9.e+-]+ +[0-9.e+-]+ +([0-9.e+-]+)")
    bench = [json.loads(line) for line in (f / "bench.jsonl").read_text().splitlines()] if (f / "bench.jsonl").exists() else []
    for b in bench:
        r[f"steps_per_s_{b['label']}"] = round(b["steps_per_s"], 3)
        r[f"peak_mib_{b['label']}"] = peak(f / f"bench_{b['label']}_peak.json")
    log = (f / "switch.log").read_text() if (f / "switch.log").exists() else ""
    r["head_during_bench"] = "yes" if re.search(r"bench: \S+ \(.*\), head: yes", log) else "no"
    m = re.search(r"processes: (\d+), (\d+) MiB", log.split("head before the benchmark")[-1]) if "head before the benchmark" in log else None
    r["head_mib_before_bench"] = int(m.group(2)) if m else None
    r["probe_head_peak_mib"] = peak(f / "probe_head_peak.json")
    for v in ("old_bf16", "new", "old_fp32"):
        r[f"parity_peak_mib_{v}"] = peak(f / f"parity_{v}_peak.json")
    rs = f / "first_steps" / "resume_steps.txt"
    r["first_steps_nan_inf"] = grab(rs, r"NaN or inf values in any column: (\d+)", int)
    r["first_steps_rows"] = grab(rs, r"new code: rows (\d+)", int)
    r["first_steps_loss_mean"] = grab(rs, r"mean of the new steps ([0-9.]+)")
    r["old_loss_mean"] = grab(rs, r"against the old mean ([0-9.]+)")
    r["loss_shift_old_std"] = grab(rs, r"\(([+-][0-9.]+) old std")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folders", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = [row(f) for f in a.folders]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["\t".join(keys)] + ["\t".join("" if r.get(k) is None else str(r.get(k)) for k in keys) for r in rows]
    Path(a.out).write_text("\n".join(lines) + "\n")
    for k in keys:
        print(f"{k:<28}" + "".join(f"{'' if r.get(k) is None else str(r.get(k)):>40}" for r in rows))


if __name__ == "__main__":
    main()
