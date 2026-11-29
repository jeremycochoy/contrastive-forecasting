"""#489: the box scripts of the run (reports/2026-11-29_dark_green_timestral_data/scripts) and
the options that #489 gives to start_box.sh and pull_box.sh of #482.

setup_box.sh must put no Hugging Face token on the box, end with exit code 2 at a failure, and
write setup_done_<run> as its last step only. The tests replace ssh and rsync, as
tests/test_482_box_scripts.py: the "box" is a local folder, and ssh runs its command here.
"""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_482_box_scripts import FAKE_BOX, write

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "reports" / "2026-11-29_dark_green_timestral_data" / "scripts"
ABLATIONS = REPO_ROOT / "reports" / "2026-11-27_paper_ablations" / "scripts"
RUN, CODE, HEAD_CODE = "g166b_w320e6f6_timestral_mix", "code_0123abcd", "ff_code_89abcdef"

# setup_base_box.sh in the tests: the lines of its checks. FAKE_PIP_RC sets the code of pip.
FAKE_BASE = '''#!/bin/bash
echo "pip rc ${FAKE_PIP_RC:-0}"
echo "gift-eval rc 0"
echo "GIFT-Eval data md5 match"
echo "imports rc 0"
'''


@pytest.fixture
def env(tmp_path):
    """The folders of elisa (CF, HP64), the box folder and the fake tools."""
    cf, hp, box = tmp_path / "cf", tmp_path / "hp64", tmp_path / "box"
    for folder in (CODE, HEAD_CODE):
        write(cf / folder / "src" / "models.py", f"{folder}\n")
        write(cf / folder / "experiments" / "hf_token.txt", "")
    write(cf / "box_train" / RUN / f"run_{RUN}.sh", "  --encoder-type gru\n")
    write(hp / "box" / "start_follow_w320e6f6_box.sh", "echo follower\n")
    write(hp / "bench_1123" / "train_heads_tf32.py", "heads\n")
    write(tmp_path / "base.sh", FAKE_BASE)
    (box / "ff").mkdir(parents=True)          # setup_base_box.sh makes it on a box
    return dict(os.environ, PATH=f"{FAKE_BOX}:{os.environ['PATH']}",
                REAL_RSYNC=shutil.which("rsync"), FAKE_LOG=str(tmp_path / "fake.log"),
                CF=str(cf), HP64=str(hp), BOX_H=str(box), BASE_SETUP=str(tmp_path / "base.sh"),
                HEADS_MD5=hashlib.md5(b"heads\n").hexdigest()[:8],
                BOX="root@box", BOX_PORT="22", CODE=CODE, HEAD_CODE=HEAD_CODE, RUN=RUN)


def run(script, env, **extra):
    return subprocess.run(["bash", str(script)], capture_output=True, text=True,
                          env=dict(env, **extra), timeout=300)


def set_up(env, **extra):
    return run(SCRIPTS / "setup_box.sh", env, **extra)


def done_file(env):
    return Path(env["BOX_H"]) / f"setup_done_{RUN}"


def test_a_setup_with_no_failure_writes_the_setup_file(env):
    out = set_up(env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert done_file(env).read_text().startswith(f"run {RUN} code {CODE} head_code {HEAD_CODE} ")
    assert out.stdout.count(" md5 match ") == 5       # its 5 copies
    box = Path(env["BOX_H"])
    assert (box / "ff" / "code" / "src" / "models.py").read_text() == f"{HEAD_CODE}\n"
    assert (box / CODE / "src" / "models.py").read_text() == f"{CODE}\n"


def test_the_token_files_of_the_box_are_empty(env):
    assert "no token on the box" in set_up(env).stdout
    files = list(Path(env["BOX_H"]).rglob("hf_token*"))
    assert len(files) == 2 and all(f.read_bytes() == b"" for f in files)


@pytest.mark.parametrize("folder", [CODE, HEAD_CODE])
def test_a_code_folder_with_a_token_stops_the_setup_before_any_copy(env, folder):
    write(Path(env["CF"]) / folder / "experiments" / "hf_token.txt", "hf_secret\n")
    out = set_up(env)
    assert out.returncode == 2 and "gets no token" in out.stdout
    assert "hf_secret" not in out.stdout + out.stderr
    assert not (Path(env["BOX_H"]) / CODE).exists() and not done_file(env).exists()


@pytest.mark.parametrize("folder", [CODE, HEAD_CODE])
def test_a_code_folder_with_no_token_file_stops_the_setup(env, folder):
    (Path(env["CF"]) / folder / "experiments" / "hf_token.txt").unlink()
    out = set_up(env)
    assert out.returncode == 2 and "no token file" in out.stdout


def test_a_token_that_the_box_holds_already_stops_the_setup(env):
    write(Path(env["BOX_H"]) / "ff" / "old" / "hf_token.txt", "hf_secret\n")
    out = set_up(env)
    assert out.returncode == 2 and "the box holds a token" in out.stdout
    assert "hf_secret" not in out.stdout + out.stderr and not done_file(env).exists()


@pytest.mark.parametrize("fault, why", [
    (dict(FAKE_RSYNC_FAIL=CODE), "rsync of"),
    (dict(FAKE_RSYNC_FAIL="ff/code"), "rsync of"),
    (dict(FAKE_RSYNC_CORRUPT=RUN), "md5 MISMATCH"),
    (dict(FAKE_RSYNC_CORRUPT="train_heads_tf32.py"), "md5 MISMATCH"),
    (dict(FAKE_PIP_RC="1"), "no line 'pip rc 0'"),
    (dict(HEADS_MD5="00000000"), "is not md5"),
    (dict(CODE="code_none"), "no "),
])
def test_each_failure_stops_the_setup_and_removes_the_older_setup_file(env, fault, why):
    out = set_up(env, **fault)
    assert out.returncode == 2 and why in out.stdout, out.stdout + out.stderr
    assert not done_file(env).exists()


def test_a_second_setup_of_a_failed_box_passes(env):
    assert set_up(env, FAKE_RSYNC_FAIL="ff/code").returncode == 2
    assert set_up(env).returncode == 0 and done_file(env).exists()


def test_the_setup_of_the_cooldown_works_on_the_box_of_the_training(env):
    assert set_up(env).returncode == 0
    cooldown = RUN + "_cd125to1em6"
    write(Path(env["CF"]) / "box_train" / cooldown / f"run_{cooldown}.sh", "x\n")
    write(Path(env["BOX_H"]) / RUN / "ckpt" / "a.pth", "a file of the training\n")
    out = set_up(env, RUN=cooldown)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (Path(env["BOX_H"]) / f"setup_done_{cooldown}").exists() and done_file(env).exists()


def base_code():
    """The lines of setup_base_box.sh that run."""
    text = (SCRIPTS / "setup_base_box.sh").read_text()
    return "\n".join(line for line in text.splitlines() if not line.startswith("#"))


def test_the_base_setup_copies_no_code_and_no_token():
    assert "token" not in base_code() and "ff/code" not in base_code()


def test_pip_installs_only_the_pinned_file_under_the_age_rule():
    installs = [line for line in base_code().splitlines() if "pip install" in line]
    assert len(installs) == 1 and installs[0].count("pip install") == 1
    assert "PIP_UPLOADED_PRIOR_TO=P7D pip install -q --no-deps -r " in installs[0]


def test_the_base_setup_gives_gift_eval_to_python(tmp_path):
    """The command of the .pth file, as the box gets it, with the site folder in tmp_path."""
    write(tmp_path / "ssh", '#!/bin/bash\necho "${@: -1}" >> "$SSH_LOG"\n', 0o755)
    line = next(line for line in base_code().splitlines() if "gift_eval_src.pth" in line)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", BOX="b", BOX_PORT="1",
               SSH_LOG=str(tmp_path / "log"))
    subprocess.run(["bash", "-c", f'x() {{ ssh "$BOX" "$@"; }}\n{line}'], env=env, check=True)
    command = (tmp_path / "log").read_text().split("; echo gift-eval rc")[0]
    write(tmp_path / "site.py", f"def getsitepackages():\n    return [{str(tmp_path)!r}]\n")
    command = command.replace("python3 -c '", f"python3 -c 'import sys; sys.path.insert(0, \"{tmp_path}\"); sys.modules.pop(\"site\", None); ")
    subprocess.run(["bash", "-c", command], check=True)
    assert (tmp_path / "gift_eval_src.pth").read_text() == "/root/workspaces/gift-eval/src\n"


# ── The scripts of #482 that the run uses ────────────────────────────────────

START = dict(SHORT="mix", LABEL="cf-489", ID="1", MAX_HOURS="0")


def start(env, **extra):
    """start_box.sh of #482. The stop file ends its puller at once."""
    write(Path(env["CF"]) / "logs" / "stop_pull_mix", "")
    return run(ABLATIONS / "start_box.sh", env, **{**START, **extra})


def test_the_start_gives_the_count_of_the_starts_to_the_supervisor(env):
    assert set_up(env).returncode == 0
    out = start(env, MAX_STARTS="20")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "MAX_STARTS=20 setsid" in Path(env["FAKE_LOG"]).read_text()


def test_the_start_keeps_5_starts_by_default(env):
    assert set_up(env).returncode == 0
    start(env)
    assert "MAX_STARTS=5 setsid" in Path(env["FAKE_LOG"]).read_text()


@pytest.mark.parametrize("s3_args", ["", "--card cf-489 --keep-optimizer 125 --every-save"])
def test_the_puller_gives_its_options_to_the_s3_copies(env, tmp_path, s3_args):
    """One poll: the stub of python3 logs its arguments, the stub of sleep ends the puller."""
    stop = Path(env["CF"]) / "logs" / "stop_pull_mix"
    stubs = tmp_path / "stubs"
    write(stubs / "python3", f'#!/bin/bash\necho "$*" >> {tmp_path / "args.log"}\n', 0o755)
    write(stubs / "sleep", f'#!/bin/bash\nmkdir -p {stop.parent} && touch {stop}\n', 0o755)
    out = run(ABLATIONS / "pull_box.sh", env, SHORT="mix", LABEL="cf-489", ID="1",
              PY=str(stubs / "python3"), PATH=f"{stubs}:{env['PATH']}",
              **({"S3_ARGS": s3_args} if s3_args else {}))
    assert out.returncode == 0, out.stdout + out.stderr
    args = (tmp_path / "args.log").read_text()
    assert f" copy {RUN} root@box 22 --stops 10 25" in args
    assert args.strip().endswith(("s3_box_record.tsv " + s3_args).strip())


# ── The folder of the tools, and the start of a run ──────────────────────────

@pytest.fixture
def tools(env, tmp_path):
    """The folder of deploy_tools.sh, with a start_box.sh that prints its settings."""
    out = subprocess.run(["bash", str(SCRIPTS / "deploy_tools.sh"), str(tmp_path / "tools")],
                         capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    write(tmp_path / "tools" / "start_box.sh",
          '#!/bin/bash\necho "CF=$CF RUN=$RUN STOPS=$STOPS MAX_STARTS=$MAX_STARTS S3=$S3_ARGS"\n')
    return tmp_path / "tools"


def test_the_tools_folder_holds_each_tool(tools, env):
    names = {p.name for p in tools.iterdir()}
    assert names == {"setup_box.sh", "setup_base_box.sh", "start_run.sh", "start_box.sh",
                     "pull_box.sh", "s3_box_copy.py", "hb_check.sh", "SOURCE"}
    assert (tools / "SOURCE").read_text().startswith("commit ")
    again = subprocess.run(["bash", str(SCRIPTS / "deploy_tools.sh"), str(tools)],
                           capture_output=True, text=True, env=env, timeout=120)
    assert again.returncode == 2


@pytest.mark.parametrize("name, stops", [(RUN, "10 25 50 75 100 125 150 166"),
                                         (RUN + "_cd125to1em6", "140 150 166")])
def test_the_start_of_a_run_gives_the_settings_of_489(tools, env, name, stops):
    out = run(tools / "start_run.sh", {k: v for k, v in env.items() if k != "CF"}, RUN=name)
    assert out.stdout.strip() == (
        f"CF=/home/jupyter/cf_runs/cf-489 RUN={name} STOPS={stops} MAX_STARTS=20 "
        "S3=--card cf-489 --keep-optimizer 125 --every-save")


def test_the_stops_of_a_resume_on_a_new_box_win(tools, env):
    assert "STOPS=150 166 " in run(tools / "start_run.sh", env, STOPS="150 166").stdout
