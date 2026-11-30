"""#489: the scripts that put the artefacts of the base run and of its cooldown in the report
folder (reports/2026-11-29_dark_green_timestral_data/scripts: per_config.py, losses_every_500.py,
run_record.py and s3_logs.py). The tests use small files and a fake S3 client.
"""
import base64
import gzip
import hashlib
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "reports" / "2026-11-29_dark_green_timestral_data"
RUN = "g166b_w320e6f6_timestral_mix"
RUN_CD = RUN + "_cd125to1em6"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_489", REPORT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pc, le, rr, s3 = (load(name) for name in ("per_config", "losses_every_500", "run_record",
                                          "s3_logs"))


# ── The result rows of each stop ─────────────────────────────────────────────

def write_stop(ff, run, k, configs=97):
    folder = ff / "heads" / "eval" / f"{run}_bb{k}k_h30k_control"
    (folder / "gift").mkdir(parents=True)
    rows = "".join(f"config_{i}/H/short,contrastive_tiny,{k + i / 1000}\n" for i in range(configs))
    (folder / "gift" / "all_results.csv").write_text("dataset,model,mase\n" + rows)
    (folder / "machine.txt").write_text(f"scored on the box, {run} {k}k\n")


@pytest.fixture
def ff(tmp_path):
    folder = tmp_path / "ff"
    for run, k in pc.stops():
        write_stop(folder, run, k)
    return folder


def test_each_copy_has_the_bytes_of_its_stop_and_the_readme_names_its_source(ff, tmp_path):
    pc.main(["--ff", str(ff), "--out", str(tmp_path / "report")])
    out = tmp_path / "report" / "results" / "per_config"
    for run, k in pc.stops():
        source = pc.source(ff, run, k) / "gift" / "all_results.csv"
        assert (out / f"{run}_bb{k}k.csv").read_bytes() == source.read_bytes()
    assert len(list(out.glob("*.csv"))) == 8 + 3
    lines = [line for line in (out / "README.md").read_text().splitlines()
             if line.startswith("| ") and line[2].isdigit()]
    assert len(lines) == 8 + 3
    assert lines[0] == (f"| 10k | `{RUN}_bb10k.csv` | `{RUN}_bb10k_h30k_control/gift/"
                        f"all_results.csv` | scored on the box, {RUN} 10k |")
    assert lines[-1] == (f"| 166k | `{RUN_CD}_bb166k.csv` | `{RUN_CD}_bb166k_h30k_control/gift/"
                         f"all_results.csv` | scored on the box, {RUN_CD} 166k |")


@pytest.mark.parametrize("run, k", [(RUN, 125), (RUN_CD, 150)])
@pytest.mark.parametrize("configs", [96, 98])
def test_a_stop_with_other_than_97_configurations_stops_the_copy(tmp_path, run, k, configs):
    ff = tmp_path / "ff"
    for other, stop in pc.stops():
        write_stop(ff, other, stop, configs=configs if (other, stop) == (run, k) else 97)
    with pytest.raises(SystemExit, match=f"{run} {k}k"):
        pc.main(["--ff", str(ff), "--out", str(tmp_path / "report")])
    assert not (tmp_path / "report").exists()


def test_a_stop_with_no_file_stops_the_copy(ff, tmp_path):
    (pc.source(ff, RUN_CD, 166) / "gift" / "all_results.csv").unlink()
    with pytest.raises(SystemExit, match=f"{RUN_CD} 166k"):
        pc.main(["--ff", str(ff), "--out", str(tmp_path / "report")])


def test_the_runs_and_the_stops_are_those_of_the_score_table():
    assert [(run, stops) for _, run, stops in load("score_table").RUNS] == pc.RUNS


# ── The losses at each 500th step ────────────────────────────────────────────

def write_losses(path, steps, last_newline=True):
    text = "step,loss,u_batch\n" + "".join(f"{s},{1 / s!r},0.5{s}\n" for s in steps)
    path.write_text(text if last_newline else text[:-1])
    return path


@pytest.mark.parametrize("last_newline", [True, False])
def test_the_file_keeps_the_header_and_the_text_of_each_500th_step(tmp_path, last_newline):
    source = write_losses(tmp_path / "losses.csv", range(1, 1001), last_newline)
    le.main(["--losses", str(source), "--out", str(tmp_path)])
    lines = source.read_text().splitlines()
    assert (tmp_path / "results" / "train_losses_every_500.csv").read_text().splitlines() == [
        lines[0], lines[500], lines[1000]]


@pytest.mark.parametrize("steps, why", [([1, 2, 2], "follows the step 2"),
                                        ([1, 3, 2], "follows the step 3"),
                                        (["1", "2.0"], "not a whole number")])
def test_a_step_that_does_not_go_up_or_is_not_whole_stops_the_script(tmp_path, steps, why):
    source = tmp_path / "losses.csv"
    source.write_text("step,loss\n" + "".join(f"{s},1.0\n" for s in steps))
    with pytest.raises(SystemExit, match=why):
        le.main(["--losses", str(source), "--out", str(tmp_path)])
    assert not (tmp_path / "results").exists()


def test_a_file_with_no_step_column_stops_the_script(tmp_path):
    source = tmp_path / "losses.csv"
    source.write_text("loss,step\n1.0,1\n")
    with pytest.raises(SystemExit, match="step"):
        le.main(["--losses", str(source), "--out", str(tmp_path)])


def test_the_rows_of_the_cooldown_go_to_their_own_file(tmp_path):
    source = write_losses(tmp_path / "losses.csv", range(125001, 126001))
    le.main(["--run", RUN_CD, "--losses", str(source), "--out", str(tmp_path)])
    lines = source.read_text().splitlines()
    assert [p.name for p in (tmp_path / "results").iterdir()] == [
        "train_losses_every_500_cooldown.csv"]
    assert (tmp_path / "results" / "train_losses_every_500_cooldown.csv").read_text().splitlines() \
        == [lines[0], lines[500], lines[1000]]
    assert le.LOSSES.format(run=RUN_CD) == (f"/home/jupyter/cf_runs/cf-489/{RUN_CD}/ckpt/"
                                            f"{RUN_CD}_losses.csv")


# ── The run record ───────────────────────────────────────────────────────────

TRAIN_LOG = """Command line: train.py --batch-size 256
Training for 166000 steps, bs=256, mix_ratio=0.1, mixup_p=0.3
Data: MIX 80% HF + 10% synth (composite) + 10% crossfade, hf_bs=204, synth_bs=26, cross_bs=26
[  200] loss=36.9471  ema_loss=58.8235
  timing: data=3.4ms  fwd=223.1ms  bwd=202.6ms  total=429.9ms
[gift_pretrain] range read a.arrow [0, 10) failed, try 1/20: 429 Client Error: Too Many Requests
[gift_pretrain] range read b.arrow [0, 10) failed, try 1/20: HTTP 403, 0 bytes
[gift_pretrain] a source file failed, retry 1/3: HTTP 401, 0 bytes
[  400] loss=nan  ema_loss=NaN
Data: each crossfade row blends 2 rows, synthetic seed [20270520, 0]
Done in 17.8h. Best gap=0.2290 at step 134000
[W1130 10:55:26] Warning: PYTORCH_CUDA_ALLOC_CONF is deprecated
"""


@pytest.fixture
def logs(tmp_path):
    mirror = tmp_path / RUN
    (mirror / "logs_box").mkdir(parents=True)
    (mirror / "logs_box" / "supervise.log").write_text(
        "start 1 of 20\nthe trainer ended with code 0\nthe 166k checkpoint exists, end\n")
    (mirror / "logs_box" / "train.log").write_text(TRAIN_LOG)
    follower = tmp_path / "follow.log"
    follower.write_text("[10k] score control: 0.9844\n[10k] WAVE_END rc=0\n[25k] WAVE_END rc=0\n")
    return mirror, follower


def test_the_record_holds_the_lines_and_the_counts_of_the_logs(logs, tmp_path):
    mirror, follower = logs
    rr.main(["--mirror", str(mirror), "--follower", str(follower), "--out", str(tmp_path)])
    text = (tmp_path / "results" / "run_record.txt").read_text()
    lines = text.splitlines()
    assert lines[3:6] == ["start 1 of 20", "the trainer ended with code 0",
                          "the 166k checkpoint exists, end"]
    for line in TRAIN_LOG.splitlines()[1:3] + [TRAIN_LOG.splitlines()[9]]:
        assert line in lines
    assert "Done in 17.8h. Best gap=0.2290 at step 134000" in lines
    assert "Command line: train.py --batch-size 256" not in lines
    counts = {line.split(": ")[0]: int(line.split(": ")[1].split()[0]) for line in lines
              if " (pattern " in line}
    assert counts == {"HTTP 401": 1, "HTTP 403": 1, "HTTP 429": 1, "lines of the stream module": 3,
                      "failed range reads (each one read again)": 2, "retries of a chunk": 1,
                      "NaN (any case)": 1, "tracebacks": 0}
    # The timing value 429.9 is not an HTTP answer.
    assert "a bare 401, 403 or 429 that is not an HTTP answer: 1 lines" in lines
    assert lines[-2:] == ["[10k] WAVE_END rc=0", "[25k] WAVE_END rc=0"]


def test_a_log_with_no_end_says_so(logs, tmp_path):
    mirror, follower = logs
    log = mirror / "logs_box" / "train.log"
    log.write_text(log.read_text().replace("Done in", "Stopped at"))
    rr.main(["--mirror", str(mirror), "--follower", str(follower), "--out", str(tmp_path)])
    assert "no line 'Done in'" in (tmp_path / "results" / "run_record.txt").read_text()


RESUME_LOG = """Command line: train.py --resume init/run_125k.pth
  [checkpoint] Restored optimizer from init/run_125k_optimizer.pth (step=125000, best_ff=0.2213)
  [lr] WARNING: the checkpoint holds (0.001, 'cosine') and the command line names (0.001, \
'exponential'). The command line wins.
Resumed from init/run_125k.pth at step 125000
Training for 166000 steps, bs=256
Data: MIX 80% HF, stream seed [20260520, 25500000]
[ 125200] loss=20.5838  ema_loss=21.5272
Done in 4.6h. Best gap=0.2385 at step 154600
"""
RATE_LOG = """-rw-r--r-- 1 root root 122211053 12:00:46 run_130k_optimizer.pth
step 130000: base rates [0.000430664951], 1e-3 x 0.5^((130000 - 125000) / 4114) = 0.000430664951
hf_rows_consumed 26520000 (step x 204 = 26520000), lr_schedule {'decay_shape': 'exponential'}
[ 130000] loss=21.2021  ema_loss=21.8809
"""


def test_the_record_of_the_cooldown_holds_the_resume_and_the_rate(logs, tmp_path):
    mirror, follower = logs
    train = mirror / "logs_box" / "train.log"
    train.write_text(RESUME_LOG)
    rate = tmp_path / "rate.log"
    rate.write_text(RATE_LOG)
    rr.main(["--run", RUN_CD, "--mirror", str(mirror), "--follower", str(follower),
             "--rate", str(rate), "--out", str(tmp_path)])
    assert [p.name for p in (tmp_path / "results").iterdir()] == ["run_record_cooldown.txt"]
    lines = (tmp_path / "results" / "run_record_cooldown.txt").read_text().splitlines()
    resume = lines.index(f"## train.log ({train}): the resume")
    assert lines[resume + 1:resume + 4] == RESUME_LOG.splitlines()[1:4]
    data = lines.index("Data: MIX 80% HF, stream seed [20260520, 25500000]")
    start = lines.index(f"## the rate after the resume ({rate}, read_rate.py on the box)")
    assert resume < data < start
    assert lines[start + 1:start + 6] == RATE_LOG.splitlines()[1:3] + [
        "", "## train.log: the end of the training", "Done in 4.6h. Best gap=0.2385 at step 154600"]
    assert lines[-2:] == ["[10k] WAVE_END rc=0", "[25k] WAVE_END rc=0"]


def test_the_record_of_a_run_with_no_resume_has_no_resume_and_no_rate(logs, tmp_path):
    mirror, follower = logs
    rr.main(["--mirror", str(mirror), "--follower", str(follower), "--out", str(tmp_path)])
    headings = [line for line in (tmp_path / "results" / "run_record.txt").read_text().splitlines()
                if line.startswith("## ")]
    assert len(headings) == 5
    assert not any("resume" in line for line in headings)


# ── S3: the logs and the record ──────────────────────────────────────────────

class FakeS3:
    """put_object, head_object and list_objects_v2 (2 objects for each page)."""

    def __init__(self, etag=None):
        self.objects, self.etag = {}, etag

    def put_object(self, Bucket, Key, Body, ContentMD5):
        assert Bucket == s3.BUCKET
        assert base64.b64decode(ContentMD5) == hashlib.md5(Body).digest()
        self.objects[Key] = Body

    def head_object(self, Bucket, Key):
        body = self.objects[Key]
        return {"ContentLength": len(body),
                "ETag": f'"{self.etag or hashlib.md5(body).hexdigest()}"'}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=0):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        page = keys[ContinuationToken:ContinuationToken + 2]
        out = {"Contents": [{"Key": k, "Size": len(self.objects[k]),
                             "ETag": f'"{hashlib.md5(self.objects[k]).hexdigest()}"'}
                            for k in page], "IsTruncated": ContinuationToken + 2 < len(keys)}
        if out["IsTruncated"]:
            out["NextContinuationToken"] = ContinuationToken + 2
        return out if page else {"IsTruncated": False}


def write_wave(folder, run, k, name):
    """A head log and the jobs.jsonl that names the eval folder of its run and stop."""
    wave = folder / "waves" / f"multi_bb{k}k_1130_000000_{name}"
    wave.mkdir(parents=True)
    (wave / "train.log").write_text(f"the head log of {run} at {k}k\n" * 50)
    (wave / "jobs.jsonl").write_text(
        f'["--save-dir", "/workspace/hp64/ff/heads/eval/{run}_bb{k}k_h30k_control"]\n')


@pytest.fixture
def cf(tmp_path):
    """The files of the 2 runs on elisa: the mirrors, the follower folders and the 3 checks. As on
    elisa, the base folder holds an early copy of the box log of the cooldown follower, and the
    folder of the cooldown holds the head logs of the base run too."""
    root = tmp_path / "cf"
    base, cooldown = (root / "ff" / s3.RUNS[run][0] for run in (RUN, RUN_CD))
    paths = [base / "follow_tsmix_cd_box.log"]
    for run in s3.RUNS:
        mirror, follower = root / run, root / "ff" / s3.RUNS[run][0]
        paths += [mirror / "ckpt" / f"{run}_{name}.csv"
                  for name in ("losses", "latent_drift", "attn_amplitude")]
        paths += [mirror / "logs_box" / "train.log", mirror / "logs_box" / "supervise.log"]
        paths += [follower / name for name in s3.follower_logs(run)]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"the text of {path.name}\n" * 50)
    for folder, run, k, name in [(base, RUN, 10, "abcd"), (base, RUN, 166, "abcd"),
                                 (cooldown, RUN, 166, "abcd"), (cooldown, RUN_CD, 166, "efgh")]:
        write_wave(folder, run, k, name)
    for check in s3.checks(RUN, root) + s3.checks(RUN_CD, root):
        check.parent.mkdir(parents=True, exist_ok=True)
        check.write_text(f"# the check of {check.name}\nall finite: True\n")
    return root


def put_saves(client, run=RUN, steps=(0, 1, 5, 10, 100, 125, 166), optimizer=125):
    for k in steps:
        client.objects[f"{s3.prefix(run)}/ckpt/{run}_{k}k.pth"] = b"x" * k
    client.objects[f"{s3.prefix(run)}/ckpt/{run}_{optimizer}k_optimizer.pth"] = b"y"


def test_the_list_of_each_run_holds_its_logs_and_no_log_of_the_other_run(cf):
    base, cooldown = ([key for _, key, _ in s3.logs(cf, run)] for run in (RUN, RUN_CD))
    assert (len(base), len(cooldown)) == (5 + 5 + 2, 5 + 5 + 1)
    assert all(key.startswith(f"manual/cf_runs/cf-489/{RUN}/logs/") for key in base)
    assert all(key.startswith(f"manual/cf_runs/cf-489/{RUN_CD}/logs/") for key in cooldown)
    assert f"{s3.prefix(RUN)}/logs/follower/waves/multi_bb10k_1130_000000_abcd/train.log" in base
    assert not any(key.endswith("follow_tsmix_cd_box.log") for key in base)
    assert f"{s3.prefix(RUN_CD)}/logs/follower/follow_tsmix_cd_box.log" in cooldown
    assert [key for key in cooldown if "/waves/" in key] == [
        f"{s3.prefix(RUN_CD)}/logs/follower/waves/multi_bb166k_1130_000000_efgh/train.log"]
    for run in s3.RUNS:
        assert [key for _, key, gz in s3.logs(cf, run) if gz] == [
            f"{s3.prefix(run)}/logs/{run}_losses.csv.gz", f"{s3.prefix(run)}/logs/train.log.gz"]


def test_a_head_log_with_no_jobs_file_stops_the_list(cf):
    wave = cf / "ff" / s3.RUNS[RUN_CD][0] / "waves" / "multi_bb166k_1130_000000_efgh"
    (wave / "jobs.jsonl").unlink()
    with pytest.raises(SystemExit, match="is not known"):
        s3.logs(cf, RUN_CD)


def test_the_upload_puts_the_bytes_and_a_gzip_gives_the_source_again(cf, capsys):
    client = FakeS3()
    files = s3.logs(cf)
    s3.upload(client, files)
    assert set(client.objects) == {key for _, key, _ in files}
    for source, key, gz in files:
        body = client.objects[key]
        assert (gzip.decompress(body) if gz else body) == source.read_bytes()
    # The same file gives the same bytes: a second upload gives the same ETag.
    assert s3.payload(files[0][0], True) == s3.payload(files[0][0], True)
    assert len(capsys.readouterr().out.splitlines()) == len(files)


def test_an_object_that_is_not_the_bytes_stops_the_upload(cf):
    with pytest.raises(SystemExit, match="ETag 0123"):
        s3.upload(FakeS3(etag="0123"), s3.logs(cf))


def test_a_missing_source_stops_the_upload_before_a_put(cf):
    (cf / RUN / "logs_box" / "supervise.log").unlink()
    client = FakeS3()
    with pytest.raises(SystemExit, match="supervise.log"):
        s3.upload(client, s3.logs(cf))
    assert client.objects == {}


def test_the_record_lists_the_saves_in_the_order_of_the_steps_and_each_log(cf):
    client, files = FakeS3(), s3.logs(cf)
    put_saves(client)
    s3.upload(client, files)
    checks = s3.checks(RUN, cf)
    lines = s3.record(client, files, checks).splitlines()
    saves = [line.split("\t")[0].rsplit("_", 1)[-1] for line in lines
             if line.startswith(f"{s3.prefix(RUN)}/ckpt/")]
    assert saves == ["0k.pth", "1k.pth", "5k.pth", "10k.pth", "100k.pth", "125k.pth",
                     "optimizer.pth", "166k.pth"]
    assert f"## s3://{s3.BUCKET}/{s3.prefix(RUN)}/logs/: {len(files)} objects " \
           "(scripts/s3_logs.py upload)" in lines
    for source, key, gz in files:
        body = client.objects[key]
        line = f"{key}\t{len(body)}\t{hashlib.md5(body).hexdigest()}\t{source}"
        assert line + (" (gzip, mtime 0)" if gz else "") in lines
    assert lines[-8:] == ["", f"## The load check of the orchestrator: {checks[0]}",
                          "# the check of check_125k.txt", "all finite: True", "",
                          f"## The load check of the orchestrator: {checks[1]}",
                          "# the check of check_166k.txt", "all finite: True"]


def test_the_record_stops_on_a_log_that_changed_or_is_missing(cf):
    client, files = FakeS3(), s3.logs(cf)
    s3.upload(client, files)
    checks = s3.checks(RUN, cf)[:1]
    files[2][0].write_text("another text\n")
    with pytest.raises(SystemExit, match="is not the md5"):
        s3.record(client, files, checks)
    s3.upload(client, files)
    del client.objects[files[4][1]]
    with pytest.raises(SystemExit, match="not in S3"):
        s3.record(client, files, checks)


def test_the_record_stops_on_an_object_with_no_source(cf):
    client, files = FakeS3(), s3.logs(cf)
    s3.upload(client, files)
    client.objects[f"{s3.prefix(RUN)}/logs/other.log"] = b"other"
    with pytest.raises(SystemExit, match="other.log"):
        s3.record(client, files, s3.checks(RUN, cf)[:1])


def test_the_command_puts_the_logs_of_one_run_and_writes_the_record_of_both(cf, tmp_path,
                                                                           monkeypatch):
    client = FakeS3()
    monkeypatch.setattr(s3, "CF", cf)
    put_saves(client)
    put_saves(client, RUN_CD, (130, 135, 166), optimizer=166)
    s3.main(["upload"], client=client)
    assert not any(key.startswith(s3.prefix(RUN_CD) + "/logs/") for key in client.objects)
    with pytest.raises(SystemExit, match="not in S3"):
        s3.main(["record", "--out", str(tmp_path)], client=client)
    assert not (tmp_path / "results").exists()
    s3.main(["upload", "--run", RUN_CD], client=client)
    s3.main(["record", "--out", str(tmp_path)], client=client)
    text = (tmp_path / "results" / "s3_saves.txt").read_text()
    base, cooldown = text.split(f"\n# The S3 objects of {RUN_CD} (#489)")
    assert base.startswith(f"# The S3 objects of {RUN} (#489)")
    assert f"{s3.prefix(RUN)}/logs/train.log.gz\t" in base
    assert f"{s3.prefix(RUN_CD)}/logs/train.log.gz\t" in cooldown
    assert f"## s3://{s3.BUCKET}/{s3.prefix(RUN_CD)}/ckpt/: 4 objects" in cooldown
    assert base.endswith("# the check of check_166k.txt\nall finite: True\n")
    assert cooldown.endswith("# the check of check_cd_166k.txt\nall finite: True\n")
