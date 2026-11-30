"""The record of one training of #489 from its logs on elisa (read only): results/run_record.txt for
the base run, results/run_record_cooldown.txt for its cooldown (--run <base run>_cd125to1em6).

It holds:
  - each line of supervise.log.
  - the lines of train.log with the settings and the data mix ("Training for", "Data:") and its
    line "Done in".
  - for a resume only: the lines of train.log that load the save and its optimizer file and that
    set the rate ("Restored optimizer", "[lr]", "Resumed from").
  - for the cooldown only: the rate of an optimizer file after the resume (--rate, the lines
    "step ..." and "hf_rows_consumed ..." of the log of the check).
  - the count of the lines of train.log with an HTTP 401, 403 or 429 answer, a retry of the stream,
    a NaN or a traceback. The file gives each pattern.
  - the WAVE_END line of each stop in the log of the follower.

Usage: python3 run_record.py [--run <run>] [--mirror <folder>] [--follower <log>] [--rate <log>]
                             [--out <report>]
"""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CF = Path("/home/jupyter/cf_runs/cf-489")
RUN = "g166b_w320e6f6_timestral_mix"
RUN_CD = RUN + "_cd125to1em6"
# {run: (its follower folder in CF/ff, the record file, the log of the rate check or None)}.
# Runner round 2 read the 130k optimizer file of the cooldown on the box with
# CF/logs/read_rate.py: the base rate of each parameter group (its rate divided by its muP factor).
RUNS = {RUN: ("results_box_tsmix", "run_record.txt", None),
        RUN_CD: ("results_box_tsmix_cd", "run_record_cooldown.txt",
                 CF / "logs" / "rate_130k_cf-489-tsmix_cd.log")}
# (what, regular expression). The stream (src/gift_pretrain.py of the run code) logs each failed
# range read ("failed, try n/20") and each retry of a chunk ("failed, retry n/3"). An HTTP error
# shows as "HTTP <code>, ..." or as "<code> Client Error: ..." (requests).
COUNTS = [(f"HTTP {code}", rf"HTTP {code}\b|\b{code} Client Error") for code in (401, 403, 429)]
COUNTS += [("lines of the stream module", r"\[gift_pretrain\]"),
           ("failed range reads (each one read again)", r"failed, try \d+/"),
           ("retries of a chunk", r"failed, retry \d+/"),
           ("NaN (any case)", r"(?i)\bnan\b"),
           ("tracebacks", r"Traceback")]


def read(path):
    return Path(path).read_text().splitlines()


def counts(lines):
    """[(what, pattern, lines that match)], then the lines with a bare 401, 403 or 429 that are
    not an HTTP answer (a timing value, for example)."""
    found = [(what, pattern, sum(1 for line in lines if re.search(pattern, line)))
             for what, pattern in COUNTS]
    bare = [line.strip() for line in lines if re.search(r"\b(401|403|429)\b", line)
            and not any(re.search(p, line) for what, p in COUNTS if what.startswith("HTTP"))]
    return found, bare


def resume_lines(log):
    """The lines that load a save and its optimizer file and that set the rate."""
    return [line for line in log if "Restored optimizer" in line or "[lr]" in line
            or line.startswith("Resumed from")]


def record(run, supervise, train, follower, rate=None):
    """The text of the record."""
    log = read(train)
    found, bare = counts(log)
    out = [f"# The run record of {run} (#489), from its logs on elisa (read only). "
           "scripts/run_record.py writes it.", "",
           f"## supervise.log ({supervise}): each line"] + read(supervise)
    resumed = resume_lines(log)
    if resumed:
        out += ["", f"## train.log ({train}): the resume"] + resumed
    out += ["", f"## train.log ({train}): the settings and the data mix"]
    out += [line for line in log if line.startswith(("Training for", "Data:"))]
    if rate is not None:
        out += ["", f"## the rate after the resume ({rate}, read_rate.py on the box)"]
        out += [line for line in read(rate) if line.startswith(("step ", "hf_rows_consumed "))]
    done = [line for line in log if line.startswith("Done in")]
    out += ["", "## train.log: the end of the training"] + (done or ["no line 'Done in'"])
    out += ["", f"## train.log: the count of the lines that match a pattern ({len(log)} lines)"]
    out += [f"{what}: {n} (pattern {pattern})" for what, pattern, n in found]
    out += [f"a bare 401, 403 or 429 that is not an HTTP answer: {len(bare)} lines"]
    out += [f"  {line}" for line in bare]
    waves = [line for line in read(follower) if "WAVE_END" in line]
    out += ["", f"## the log of the follower ({follower}): the WAVE_END line of each stop"] + waves
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", choices=list(RUNS), default=RUN)
    p.add_argument("--mirror", type=Path, help="the mirror of the run (default: CF/<run>)")
    p.add_argument("--follower", type=Path,
                   help="the log of the follower (default: CF/ff/<follower folder of the run>/"
                        "follow_<run>.log)")
    p.add_argument("--rate", type=Path, help="the log of the rate check (default: the one of the "
                                             "run in RUNS)")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    folder, name, rate = RUNS[a.run]
    mirror = a.mirror or CF / a.run
    follower = a.follower or CF / "ff" / folder / f"follow_{a.run}.log"
    text = record(a.run, mirror / "logs_box" / "supervise.log", mirror / "logs_box" / "train.log",
                  follower, a.rate or rate)
    path = a.out / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
