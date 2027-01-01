"""The runner of tests/conftest.py (#534) on a small suite of its own, in one process with pytester: each worker
reports the result of each test, a failed test and a worker that stops fail the suite, and a test reads 1 thread and
no GPU. A wrong count of workers stops the session, and so does a file or a group of tests that no worker runs."""
import shutil
import textwrap
from pathlib import Path

import pytest

pytest_plugins = "pytester"
RUNNER = Path(__file__).with_name("conftest.py")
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


def run(pytester, suite):
    """pytester runs the test folder of ``suite`` ({file name: text}) with the runner."""
    folder = pytester.mkdir("tests")
    shutil.copy(RUNNER, folder / "conftest.py")
    for name, text in suite.items():
        (folder / name).write_text(textwrap.dedent(text))
    return pytester.runpytest_inprocess("--import-mode=importlib", "-p", "no:cacheprovider", "tests")


def test_each_result_and_each_stop_of_a_worker_reaches_the_main_process(pytester, monkeypatch):
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    result = run(pytester, SUITE)
    result.assert_outcomes(passed=4, failed=3)
    result.stdout.fnmatch_lines(["*stopped (exit code 3) in this test*", "*1 of the 7 collected tests gave no result*"])
    assert result.ret == 1


# test_kernels.py is a file of GPU_FILES: only a GPU worker collects it.
ONE_GPU_FILE = {"test_kernels.py": """
    def test_one():
        pass
    """}


@pytest.mark.parametrize("variables", [{"CF_TEST_GPU_WORKERS": "0"}, {"CF_TEST_GPU_WORKERS": "4", "CF_TEST_WORKERS": "3"},
                                       {"CF_TEST_WORKERS": "0"}, {"CF_TEST_WORKERS": "-2"}, {"CF_TEST_WORKERS": "two"}])
def test_a_wrong_count_of_workers_stops_the_session(variables, pytester, monkeypatch):
    """With no GPU worker, no worker would collect the files of GPU_FILES, and their tests would not run. The error
    names the first variable of ``variables``."""
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    result = run(pytester, ONE_GPU_FILE)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*{next(iter(variables))}={next(iter(variables.values()))}*"])


def test_a_group_that_the_next_worker_does_not_collect_fails_the_session(pytester, monkeypatch):
    """The names of the groups of test_c.py change with the process: the worker that collects the file first runs its
    group a, and the next worker that takes its group b does not find it. test_d.py keeps the second worker busy while
    the first one collects. A worker asks for its next group before the last test of its group: thus group a has a
    second test, and the first test of group a keeps the first worker busy."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, {"test_c.py": """
        import os
        import time
        import pytest

        @pytest.mark.group("a" + str(os.getpid()))
        def test_a():
            time.sleep(2)

        @pytest.mark.group("a" + str(os.getpid()))
        def test_a_last():
            pass

        @pytest.mark.group("b" + str(os.getpid()))
        def test_b():
            pass
        """, "test_d.py": """
        import time

        def test_d():
            time.sleep(1)
        """})
    result.stdout.fnmatch_lines(["*1 file or group of tests did not run: tests/test_c.py (the group b*"])
    assert result.ret == 1


def test_a_group_left_in_the_queue_fails_the_session(pytester, monkeypatch):
    """The first GPU worker stops in the first test of its first group: no other worker may run the large GPU group of
    the file. (The worker takes its next group before the last test of a group: thus the first group has 2 tests.)"""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, {"test_speed.py": """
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
