"""The runner of tests/conftest.py (#534) on a small suite of its own, in one process with pytester: each worker
reports the result of each test, a failed test and a worker that stops fail the suite, and a test reads 1 thread and
no GPU."""
import shutil
import textwrap
from pathlib import Path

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


def test_each_result_and_each_stop_of_a_worker_reaches_the_main_process(pytester, monkeypatch):
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    folder = pytester.mkdir("tests")
    shutil.copy(RUNNER, folder / "conftest.py")
    for name, text in SUITE.items():
        (folder / name).write_text(textwrap.dedent(text))
    result = pytester.runpytest_inprocess("--import-mode=importlib", "-p", "no:cacheprovider", "tests")
    result.assert_outcomes(passed=4, failed=3)
    result.stdout.fnmatch_lines(["*stopped (exit code 3) in this test*", "*1 of the 7 collected tests gave no result*"])
    assert result.ret == 1
