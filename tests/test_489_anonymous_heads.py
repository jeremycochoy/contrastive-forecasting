"""#489: the score code accepts an empty Hugging Face token file. The head trainer then reads
the stream with no token (the anonymous limit). A missing file is still refused.

The scripts: head_eval_bb.sh (the flags of a head) and run_wave.sh (the score). The follower
test runs follow_multi.sh with both, on the stubs of tests/test_482_follow_retry.py. No GPU and
no network.
"""
import os
import subprocess
from pathlib import Path

import pytest

from tests.test_482_follow_retry import (REPO_ROOT, SCRIPTS, calls, follow, make_box,
                                         save_ckpt, scores, tag, write)

RUNNER = REPO_ROOT / "reports" / "2026-08-08_rollout_depth" / "scripts" / "head_eval_bb.sh"


@pytest.fixture
def box(tmp_path):
    """The box of the follower tests, with an empty token file."""
    root, env = make_box(tmp_path)
    token_file(root).write_text("")
    return root, env


def token_file(root):
    return root / "base" / "code" / "experiments" / "hf_token.txt"


def head_flags(box):
    """One call of head_eval_bb.sh that writes the flags of a head."""
    root, env = box
    code = root / "base" / "code"
    write(code / "experiments" / "2026-04-13_gift-eval" / "scripts"
          / "train_forecasting_head.py", "")
    write(root / "bb.pth", "backbone")
    out = subprocess.run(
        ["bash", str(RUNNER), tag(), str(root / "bb.pth"), "student", "30000"],
        capture_output=True, text=True, timeout=120,
        env=dict(env, WT=str(code), CF373_ROOT=str(root / "heads"),
                 CF_RESULTS=str(root / "res"), CF_HEAD_ARGV_TO=str(root / "jobs.jsonl")))
    return out, root / "jobs.jsonl"


def test_the_head_runner_accepts_an_empty_token(box):
    out, jobs = head_flags(box)
    assert out.returncode == 0, out.stdout + out.stderr
    assert jobs.read_text().count("--backbone-path") == 1


def test_the_head_runner_refuses_a_box_with_no_token_file(box):
    token_file(box[0]).unlink()
    out, jobs = head_flags(box)
    assert out.returncode == 2 and "ABORT: no Hugging Face token file" in out.stderr
    assert not jobs.exists()


def wave(box):
    root, env = box
    write(root / "bb.pth", "backbone")
    return subprocess.run(
        ["bash", str(SCRIPTS / "run_wave.sh"), "rowa", "10", str(root / "bb.pth"), "control"],
        capture_output=True, text=True, timeout=120,
        env=dict(env, FF_TRAIN="0", FF_SCORE="0"))


def test_the_wave_accepts_an_empty_token(box):
    out = wave(box)
    assert out.returncode == 0 and "WAVE_END rc=0" in out.stdout, out.stdout + out.stderr


def test_the_wave_refuses_a_box_with_no_token_file(box):
    token_file(box[0]).unlink()
    out = wave(box)
    assert out.returncode == 2 and "ABORT: no Hugging Face token file" in out.stdout


def test_the_follower_trains_and_scores_with_no_token(box):
    save_ckpt(box, "rowa", 10)
    out = follow(box, ["rowa"], "10")
    assert out.returncode == 0, out.stdout + out.stderr
    assert ["train", "no-token", tag()] in calls(box)
    assert scores(box) == {tag(): "0.9500"}
