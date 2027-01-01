"""The runner of tests/conftest.py (#534) on a small suite of its own, in one process with pytester: each worker
reports the result of each test, a failed test and a worker that stops fail the suite, and a test reads 1 thread and
no GPU. A wrong count of workers stops the session, and so does a file or a group of tests that no worker runs."""
import os
import shutil
import site
import textwrap
from pathlib import Path

import pytest
import torch

pytest_plugins = "pytester"
RUNNER = Path(__file__).with_name("conftest.py")
USER_BASE = site.getuserbase()   # pytester sets HOME to its folder: a new process finds the user packages here
SUITE = {
    "test_a.py": """
        import os
        import torch

        def test_threads_and_no_gpu():
            assert torch.get_num_threads() == 1 and not torch.cuda.is_available()

        def test_fails():
            assert 1 == 2

        def test_stops_its_worker():
            os._exit(3)

        def test_after_the_stop():
            pass
        """,
    "test_b.py": """
        import os
        import pytest

        @pytest.mark.group("x")
        def test_x():
            pass

        @pytest.mark.group("y")
        def test_y():
            pass

        def test_plain():
            pass
        """}


@pytest.fixture(autouse=True)
def no_setting_of_the_session(monkeypatch):
    """The small suites start with the default counts of the runner, whatever the variables of the session: each test
    sets the variables that it needs. They see no GPU, as in a CPU worker: a GPU worker also runs CPU tests, and with a
    GPU the test of test_a.py would read the GPU of the worker that runs it."""
    for name in ("CF_TEST_WORKERS", "CF_TEST_GPU_WORKERS", "CF_TEST_GPU_MIB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def run(pytester, monkeypatch, suite):
    """pytester runs the test folder of ``suite`` ({file name: text}) with the runner. The runner needs a main process
    with no CUDA: a fork after the start of CUDA can not hide the GPU. Thus the suite runs in this process, or in a new
    process when CUDA runs in this one (CF_TEST_WORKERS=1 after a GPU test)."""
    folder = pytester.mkdir("tests")
    shutil.copy(RUNNER, folder / "conftest.py")
    for name, text in suite.items():
        (folder / name).write_text(textwrap.dedent(text))
    args = ("--import-mode=importlib", "-p", "no:cacheprovider", "tests")
    if not torch.cuda.is_initialized():
        return pytester.runpytest_inprocess(*args)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(RUNNER.parents[1]), os.environ.get("PYTHONPATH")])))
    monkeypatch.setenv("PYTHONUSERBASE", USER_BASE)
    return pytester.runpytest_subprocess(*args)


@pytest.mark.group("results")
def test_each_result_and_each_stop_of_a_worker_reaches_the_main_process(pytester, monkeypatch):
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    result = run(pytester, monkeypatch, SUITE)
    result.assert_outcomes(passed=4, failed=3)
    result.stdout.fnmatch_lines(["*stopped (exit code 3) in this test*", "*1 of the 7 collected tests gave no result*"])
    assert result.ret == 1


# test_kernels.py is a file of GPU_FILES: only a GPU worker collects it.
ONE_GPU_FILE = {"test_kernels.py": """
    def test_one():
        pass
    """}


@pytest.mark.group("counts")
@pytest.mark.parametrize("variables", [{"CF_TEST_GPU_WORKERS": "0"}, {"CF_TEST_GPU_WORKERS": "4", "CF_TEST_WORKERS": "3"},
                                       {"CF_TEST_WORKERS": "0"}, {"CF_TEST_WORKERS": "-2"}, {"CF_TEST_WORKERS": "two"}])
def test_a_wrong_count_of_workers_stops_the_session(variables, pytester, monkeypatch):
    """With no GPU worker, no worker would collect the files of GPU_FILES, and their tests would not run. The error
    names the first variable of ``variables``."""
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    result = run(pytester, monkeypatch, ONE_GPU_FILE)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*{next(iter(variables))}={next(iter(variables.values()))}*"])


# wait_for(pattern): the test waits for a flag file of the test folder. A flag that does not come in 120 s fails it.
WAIT = """
        import os
        import time
        from pathlib import Path

        FLAGS = Path(__file__).parent

        def wait_for(pattern, not_mine=False):
            end = time.monotonic() + 120
            while not [f for f in FLAGS.glob(pattern) if not (not_mine and f.name.endswith(f"-{os.getpid()}"))]:
                assert time.monotonic() < end, f"no flag {pattern} in 120 s"
                time.sleep(0.01)
        """


@pytest.mark.group("lost")
def test_a_group_that_the_next_worker_does_not_collect_fails_the_session(pytester, monkeypatch):
    """The names of the groups of test_c.py change with the process: the worker that collects the file first runs its
    group a, and the next worker that takes its group b does not find it. A worker asks for its next group before the
    last test of its group, thus each group that waits has a second test. Flag files give the order, not the time:
    - test_d_waits keeps the second worker until test_a runs. Thus the first worker sent group b to the main process
      before the second worker asks for its next group, 2 reports later.
    - test_a keeps the first worker until a second process collects test_c.py. Thus the second worker takes group b
      before the first worker asks for its next group."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_c.py": WAIT + """
        import pytest

        (FLAGS / f"collected-{os.getpid()}").touch()

        @pytest.mark.group("a" + str(os.getpid()))
        def test_a():
            (FLAGS / "a-runs").touch()
            wait_for("collected-*", not_mine=True)

        @pytest.mark.group("a" + str(os.getpid()))
        def test_a_last():
            pass

        @pytest.mark.group("b" + str(os.getpid()))
        def test_b():
            pass
        """, "test_d.py": WAIT + """
        def test_d_waits():
            wait_for("a-runs")

        def test_d_last():
            pass
        """})
    result.assert_outcomes(passed=4, failed=2)
    result.stdout.fnmatch_lines(["*1 file or group of tests did not run: tests/test_c.py (the group b*",
                                 "*1 of the 5 collected tests gave no result*"])
    assert result.ret == 1


@pytest.mark.group("queue")
def test_a_group_left_in_the_queue_fails_the_session(pytester, monkeypatch):
    """The one GPU worker stops in the first test of its first group: no other worker may run the large GPU group of the
    file. (The worker takes its next group before the last test of a group: thus the first group has 2 tests.)"""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    monkeypatch.setenv("CF_TEST_GPU_WORKERS", "1")
    result = run(pytester, monkeypatch, {"test_speed.py": """
        import os
        import pytest

        @pytest.mark.gpu
        @pytest.mark.group("first", first=True)
        def test_stops_its_worker():
            os._exit(3)

        @pytest.mark.gpu
        @pytest.mark.group("first", first=True)
        def test_after_the_stop():
            pass

        @pytest.mark.gpu
        @pytest.mark.group("large", large=True)
        def test_large():
            pass
        """})
    result.stdout.fnmatch_lines(["*1 file or group of tests did not run: tests/test_speed.py (the group large)*"])
    assert result.ret == 1


@pytest.mark.group("wait")
def test_a_worker_with_no_task_waits_for_the_file_that_another_worker_collects(pytester, monkeypatch):
    """2 GPU workers collect one file each, and the second one takes 1 s more. Only the first GPU worker may run the
    large GPU group of each file: it has no task during this time, and it must not end."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    file = WAIT + """
        import pytest

        (FLAGS / f"collected-{os.getpid()}").touch()
        wait_for("collected-*", not_mine=True)
        if os.getpid() == max(int(f.name.split("-")[1]) for f in FLAGS.glob("collected-*")):   # the second worker
            time.sleep(1)

        @pytest.mark.gpu
        def test_small():
            pass

        @pytest.mark.gpu
        @pytest.mark.group("large", large=True)
        def test_large():
            pass
        """
    result = run(pytester, monkeypatch, {"test_speed.py": file, "test_kernels.py": file})
    result.assert_outcomes(passed=4)
    assert result.ret == 0
