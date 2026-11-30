"""Write the 2 run folders of #489: dark green trained on the data mix of the Timestral
composite run, and its cooldown.

Each run script is the script of a dark green run with these changes only:
  - the data flags (DATA): 204 real rows, 26 composite rows and 26 crossfade rows in a step
  - the run name (NAME) and the run folder (R)
  - the code folder (WT): the run commit (EXECUTION_LOG.md)
  - the header comment.
The training comes from the reference script of #482 (seed 1 of dark green). The cooldown
comes from the script of the cooldown ``_cd125to1em6`` of seed 1 (reference/, a copy of
hp64/box_train): lr = 1e-3 x 0.5^((step - 125000) / 4114), from the 125k save to 166k. It
starts from the 125k save of the training (INIT), which ``s3_box_copy.py init`` puts on the
box. Each supervisor is the supervisor of the dark green run with the new name.

Each run folder gets run_<name>.sh, supervise_<name>.sh, logs/ and ckpt/ (the cooldown also
init/), in <out>/<name>/. The box runs it at /workspace/hp64/<name>.

Usage:
    python3 make_runs.py --code code_<sha> [--out <folder>]
"""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABLATIONS = HERE.parents[1] / "2026-11-27_paper_ablations" / "scripts"
BOX = "/workspace/hp64"
OUT = "/home/jupyter/cf_runs/cf-489/box_train"


def load_ablations():
    """make_runs.py of #482: the edits of a run script."""
    spec = importlib.util.spec_from_file_location("make_runs_482", ABLATIONS / "make_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AB = load_ablations()
COOLDOWN = "_cd125to1em6"
RUN = "g166b_w320e6f6_timestral_mix"
# The data flags. An edit is an edit of make_runs.py of #482.
DATA = [("set", "--synth-kind", "composite"), ("set", "--mix-ratio", "0.1"),
        ("drop", "--crossfade-triplets"), ("add", "--crossfade-ratio", "0.1"),
        ("add", "--crossfade-parents", "all")]
# (the new run, the dark green run, the folder of its scripts)
RUNS = [(RUN, AB.REF, ABLATIONS / "reference"),
        (RUN + COOLDOWN, AB.REF + COOLDOWN, HERE / "reference")]


def header(name, ref):
    """The header comment of a run script."""
    what = "dark green trained on the data mix of the Timestral composite run"
    if name.endswith(COOLDOWN):
        what = (f"the cooldown of {RUN} from its 125k save, "
                "lr = 1e-3 x 0.5^((step - 125000) / 4114), about 1e-6 at 166k")
    changes = ", ".join(" ".join(edit) for edit in DATA)
    return (f"# {name}: {what} (#489).\n"
            f"# The run {ref} with the data flags only: {changes}.\n"
            "# Written by reports/2026-11-29_dark_green_timestral_data/scripts/make_runs.py.")


def run_script(text, name, ref, code):
    """The run script of ``name``, from the text of the run script of ``ref``."""
    lines, start, end = AB.args_block(text)
    lines[start:end] = AB.apply_edits(lines[start:end], DATA)
    # The history of the dark green run (its header) ends where the comment on the resume
    # starts. The rest of the script stays.
    first = next(i for i, line in enumerate(lines) if line.startswith("# A start with"))
    text = "\n".join([lines[0], header(name, ref)] + lines[first:])
    text = AB.replace_once(text, r'^R="\$\{R:-.*\}"$', f'R="${{R:-{BOX}/{name}}}"')
    text = AB.replace_once(text, r'^WT="\$\{WT:-.*\}"$', f'WT="${{WT:-{BOX}/{code}}}"')
    text = AB.replace_once(text, rf'^NAME="{ref}"$', f'NAME="{name}"')
    if name.endswith(COOLDOWN):
        text = AB.replace_once(text, r'^INIT="[^"]*"', f'INIT="$R/init/{RUN}_125k.pth"')
    return text


def write_run(name, ref, scripts, code, out):
    """Write the folder of a run. It refuses to write over a folder."""
    folder = Path(out) / name
    folder.mkdir(parents=True)
    for sub in ("logs", "ckpt") + (("init",) if name.endswith(COOLDOWN) else ()):
        (folder / sub).mkdir()
    text = (scripts / f"run_{ref}.sh").read_text()
    (folder / f"run_{name}.sh").write_text(run_script(text, name, ref, code))
    supervisor = (scripts / f"supervise_{ref}.sh").read_text()
    (folder / f"supervise_{name}.sh").write_text(supervisor.replace(ref, name))
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the code folder, code_<sha>")
    p.add_argument("--out", default=OUT)
    a = p.parse_args(argv)
    for name, ref, scripts in RUNS:
        print("wrote", write_run(name, ref, scripts, a.code, a.out))


if __name__ == "__main__":
    main()
