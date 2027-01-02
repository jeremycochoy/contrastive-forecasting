"""The runner of tests/conftest.py (#534) on a small suite of its own, in one process with pytester: each worker reports
the result of each test and each skip of a module, a failed test, a failed doctest and a worker that stops fail the
suite, and a test reads 1 thread and no GPU. A file that pytest ignores does not run. A wrong count of workers or a GPU
memory limit below 1 MiB stops the session, and so does a file or a group of tests that no worker runs. The limit of
-x and --maxfail and a collection error stop the workers at once (SIGKILL after STOP_SECONDS), and a worker stops at its
own limit. A worker with no task waits while a task can come for it."""
import os
import shutil
import site
import textwrap
from pathlib import Path

import conftest  # the runner: pytest puts this folder on sys.path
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
    for name in ("CF_TEST_WORKERS", "CF_TEST_GPU_WORKERS", "CF_TEST_GPU_MIB", "CF_TEST_STOP_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # No plugin of the installed packages, as with the -p no: options of pytest.ini: the plugins of hydra and anyio take
    # 0.9 s of CPU time at their first import in a worker, and the search of the plugins 0.05 s in each session.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")


def run(pytester, monkeypatch, suite, *options, cache=False):
    """pytester runs the test folder of ``suite`` ({file name: text}) with the runner and the pytest ``options``. The
    runner needs a main process with no CUDA: a fork after the start of CUDA can not hide the GPU. Thus the suite runs
    in this process, or in a new process when CUDA runs in this one (CF_TEST_WORKERS=1 after a GPU test). cache: the
    session has the cache of pytest (the folder .pytest_cache), else -p no:cacheprovider. A second session of a test
    reads the same folder."""
    folder = pytester.path / "tests"
    folder.mkdir(exist_ok=True)
    shutil.copy(RUNNER, folder / "conftest.py")
    for name, text in suite.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(textwrap.dedent(text))
    args = ("--import-mode=importlib", *(() if cache else ("-p", "no:cacheprovider")), *options, "tests")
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


@pytest.mark.group("counts")
@pytest.mark.parametrize("limits", ["800,0", "-5"])
def test_a_gpu_memory_limit_below_1_mib_stops_the_session(limits, pytester, monkeypatch):
    """The input of review 8 of #534: the limit 0 gave its GPU worker no limit. A negative limit gave an error in the
    first GPU test of its worker."""
    monkeypatch.setenv("CF_TEST_WORKERS", "3")
    monkeypatch.setenv("CF_TEST_GPU_MIB", limits)
    result = run(pytester, monkeypatch, ONE_GPU_FILE)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*CF_TEST_GPU_MIB={limits}*"])


@pytest.mark.group("counts")
def test_a_gpu_worker_takes_no_cpu_task_while_a_gpu_task_can_come():
    """Workers.next_task, with no process: while the queue has a GPU file or a GPU group for it, or while another worker
    collects a GPU file, a GPU worker takes a GPU task or waits (None). A CPU task then goes to a CPU worker. A large
    GPU group is for the first GPU worker only: another GPU worker then takes the CPU task. The GPU tests wait for the
    GPU, and a CPU test in a GPU worker made the GPU workers end last (#534)."""
    workers = conftest.Workers.__new__(conftest.Workers)
    gpu, first = ({"gpu": True, "first_gpu": head, "collects": None} for head in (False, True))
    cpu = {"gpu": False, "first_gpu": False, "collects": None}
    workers.pool = {"gpu": gpu, "first": first, "cpu": cpu}
    cpu_task, gpu_file = (("tests/test_a.py",), None, False, False), (("tests/test_speed.py",), None, True, False)
    large = (("tests/test_speed.py",), (True, "default-model", True), True, True)
    workers.queue = [cpu_task, gpu_file]
    assert workers.next_task(gpu) == 1 and workers.next_task(cpu) == 0
    workers.queue, first["collects"] = [cpu_task], gpu_file[0]
    assert workers.next_task(gpu) is None and workers.next_task(cpu) == 0
    workers.queue, first["collects"] = [cpu_task, large], None
    assert workers.next_task(gpu) == 0 and workers.next_task(first) == 1
    workers.queue = [cpu_task]
    assert workers.next_task(gpu) == workers.next_task(first) == 0


@pytest.mark.group("counts")
def test_the_runner_takes_5_gpu_workers_only_when_the_gpu_has_the_memory_for_them():
    """counts(the variables, the free memory of each GPU in the order of the PCI bus, the count of cores): 6 CPU
    workers, and 5 GPU workers when the first GPU of CUDA_VISIBLE_DEVICES has MIB_FOR_5_GPU_WORKERS free, else 3. An
    explicit CF_TEST_WORKERS or CF_TEST_GPU_WORKERS keeps its value. With another order of the GPUs, or a value that is
    not an index, the runner reads the GPU with the least free memory. With no nvidia-smi, 3 GPU workers."""
    need = conftest.MIB_FOR_5_GPU_WORKERS
    pci = {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert conftest.counts(pci, [need - 1, need], 32) == (11, 5, need)
    assert conftest.counts({**pci, "CUDA_VISIBLE_DEVICES": "1,0"}, [need - 1, need], 32) == (11, 5, need)
    assert conftest.counts(pci, [need, need - 1], 32) == (9, 3, need - 1)
    assert conftest.counts({**pci, "CF_TEST_GPU_WORKERS": "5"}, [0, 0], 32) == (9, 5, 0)
    assert conftest.counts({**pci, "CF_TEST_WORKERS": "4"}, [need, need], 32) == (4, 4, need)
    assert conftest.counts({"CUDA_VISIBLE_DEVICES": "1"}, [need - 1, need], 32) == (9, 3, need - 1)
    assert conftest.counts({**pci, "CUDA_VISIBLE_DEVICES": "GPU-5b1c"}, [need, need], 8) == (8, 5, need)
    assert conftest.counts({}, [], 32) == (9, 3, None)
    assert conftest.counts({"CF_TEST_GPU_WORKERS": "two"}, [], 32) == (9, None, None)


BUS_0, BUS_1 = "00000000:41:00.0", "00000000:61:00.0"   # the PCI bus ids of the 2 GPUs of elisa


@pytest.mark.group("counts")
@pytest.mark.parametrize("script, free", [(f"echo '{BUS_0}, 3499'; echo '{BUS_1}, 3500'", [3499, 3500]),
                                          (f"echo '{BUS_1}, 5000'; echo '{BUS_0}, 3000'", [3000, 5000]),
                                          ("echo error; exit 9", []), (None, [])],
                         ids=["2 GPUs", "the rows in the reverse order", "an error", "no nvidia-smi"])
def test_the_runner_reads_the_free_memory_with_nvidia_smi(script, free, tmp_path, monkeypatch):
    """nvidia-smi gives the PCI bus id and the free memory of each GPU, with no start of CUDA in the main process. The
    runner sorts the GPUs by their bus ids: the order of CUDA_DEVICE_ORDER=PCI_BUS_ID. Before, the runner took the order
    of the rows (review 1 of PR #536). Here nvidia-smi is a script of ``script``."""
    if script is not None:
        (tmp_path / "nvidia-smi").write_text(f"#!/bin/sh\n{script}\n")
        (tmp_path / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert conftest.free_memory() == free


@pytest.mark.group("counts")
def test_the_header_says_that_the_free_memory_is_unknown_when_nvidia_smi_gives_no_answer():
    """With no nvidia-smi or an error of nvidia-smi, CUDA can use a GPU, thus the header must not say "no GPU" (review 1
    of PR #536). header(the count of workers, the count of GPU workers, the free memory in MiB or None)."""
    need = conftest.MIB_FOR_5_GPU_WORKERS
    assert conftest.header(9, 3, None) == (f"runner: 9 workers, 3 GPU workers (the free memory of the GPU is unknown, "
                                           f"5 GPU workers need {need} MiB)")
    assert conftest.header(11, 5, need) == (f"runner: 11 workers, 5 GPU workers (the GPU has {need} MiB free or more, "
                                            f"5 GPU workers need {need} MiB)")


@pytest.mark.group("doctests")
@pytest.mark.parametrize("option, file, text", [
    ((), "test_notes.txt", ">>> 1 + 1\n3\n"),
    (("--doctest-glob=*.rst",), "notes.rst", ">>> 1 + 1\n3\n"),
    (("--doctest-modules",), "helpers.py", 'def two():\n    """\n    >>> 1 + 1\n    3\n    """\n')],
    ids=["test*.txt", "--doctest-glob", "--doctest-modules"])
def test_a_failing_doctest_fails_the_suite(option, file, text, pytester, monkeypatch):
    """The input of review 8 of #534: pytest collects the doctests of the text files of --doctest-glob (test*.txt by
    default) and, with --doctest-modules, of each Python file, also of a file that is not a test file. Before, the
    workers collected the Python test files only, and the suite passed."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {file: text, "test_b.py": "def test_b():\n    pass\n"}, *option)
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == 1


@pytest.mark.group("last-failed")
def test_pytest_lf_runs_the_failed_test_of_a_run_with_workers(pytester, monkeypatch):
    """The input of review 9 of #534: pytest --lf, with the options of pytest.ini. The main process of a run with 2
    workers keeps the failed test in the cache of pytest. Then --lf runs that test only, in the main process: a worker
    collects its own files only, and there --lf would run each test of a file with no failure."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    suite = {"test_a.py": "def test_a():\n    pass\n",
             "test_b.py": "def test_b():\n    pass\n\n\ndef test_fails():\n    assert False\n"}
    run(pytester, monkeypatch, suite, cache=True).assert_outcomes(passed=2, failed=1)
    result = run(pytester, monkeypatch, {}, "--lf", cache=True)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*run-last-failure: rerun previous 1 failure*"])
    assert result.ret == pytest.ExitCode.TESTS_FAILED


def test_pytest_lf_forgets_a_collection_error_after_a_good_run(pytester, monkeypatch):
    """The input of review 10 of #534. The collection of test_a.py fails, then a run with 2 workers passes: the cache of
    pytest must forget test_a.py. Then a test of test_b.py gets a fault, and no run reads it before --lf. With no known
    failure, --lf runs all the tests and finds it. With test_a.py in the cache, --lf ran test_a.py only and passed."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    good = {"test_a.py": "def test_a():\n    pass\n", "test_b.py": "def test_b():\n    pass\n"}
    result = run(pytester, monkeypatch, dict(good, **{"test_a.py": "raise ValueError\n"}), cache=True)
    assert result.ret == pytest.ExitCode.INTERRUPTED
    run(pytester, monkeypatch, good, cache=True).assert_outcomes(passed=2)
    result = run(pytester, monkeypatch, {"test_b.py": "def test_b():\n    assert False\n"}, "--lf", cache=True)
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


def test_pytest_lf_keeps_the_tests_of_a_class_that_did_not_run_after_a_collection_error(pytester, monkeypatch):
    """The input of review 11 of #534. The collection of test_a.py fails. Then -x stops the run at the first of the 2
    failed tests of a class: the cache of pytest must hold the second test also. --lf finds it after a correction of the
    first test. --lf leaves out test_ok, which passed: with an empty cache it runs all the tests."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    ok = {"test_b.py": "def test_ok():\n    pass\n"}
    text = "class TestBoth:\n    def test_1(self):\n        assert {}\n\n    def test_2(self):\n        assert False\n"
    run(pytester, monkeypatch, {"test_a.py": "raise ValueError\n"}, cache=True)
    run(pytester, monkeypatch, {"test_a.py": text.format(False)}, "-x", cache=True).assert_outcomes(failed=1)
    result = run(pytester, monkeypatch, dict(ok, **{"test_a.py": text.format(True)}), "--lf", cache=True)
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


def test_pytest_lf_keeps_no_class_after_a_collection_error_and_a_good_run(pytester, monkeypatch):
    """The input of review 12 of #534. The collection of test_a.py fails. Then a run with 2 workers passes, and
    test_a.py has a class. The cache of pytest must then hold no file and no class: no report takes a class out of the
    cache, and with the class in the cache, --lf ran the tests of the class only and passed. test_c.py adds an error in
    the collection of a class (a parameter that its test does not take). Then a test of test_b.py gets a fault, and
    --lf runs all the tests and finds it."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    test_c = "import pytest\n\n\nclass TestC:\n    @pytest.mark.parametrize('x', [1])\n    def test_c(self{}):\n" \
             "        pass\n"
    good = {"test_a.py": "class TestA:\n    def test_a(self):\n        pass\n", "test_c.py": test_c.format(", x"),
            "test_b.py": "def test_b():\n    pass\n"}
    bad = dict(good, **{"test_a.py": "raise ValueError\n", "test_c.py": test_c.format("")})
    run(pytester, monkeypatch, bad, "--continue-on-collection-errors", cache=True).assert_outcomes(passed=1, errors=2)
    run(pytester, monkeypatch, good, cache=True).assert_outcomes(passed=3)
    result = run(pytester, monkeypatch, {"test_b.py": "def test_b():\n    assert False\n"}, "--lf", cache=True)
    result.assert_outcomes(passed=2, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


@pytest.mark.parametrize("bad", ["raise ValueError\n", "import pytest\n\n\nclass TestA:\n"
                                 "    @pytest.mark.parametrize('x', [1])\n    def test_hidden(self):\n        pass\n"], ids=["file", "class"])
def test_pytest_lf_keeps_the_tests_that_k_leaves_out_after_a_collection_error(bad, pytester, monkeypatch):
    """The input of review 13 of #534. The collection of a file, or of a class, fails. Then a run with -k leaves out
    test_hidden of the class, and a test of another file fails: the cache of pytest must hold the 2 tests. --lf finds
    test_hidden after a correction of the other test."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    text = "class TestA:\n    def test_selected(self):\n        pass\n\n    def test_hidden(self):\n        assert False\n"
    other = "def test_selected_b():\n    assert {}\n"
    run(pytester, monkeypatch, {"test_a.py": bad, "test_b.py": other.format(True)}, cache=True)
    run(pytester, monkeypatch, {"test_a.py": text, "test_b.py": other.format(False)}, "-k", "selected",
        cache=True).assert_outcomes(passed=1, failed=1)
    result = run(pytester, monkeypatch, {"test_b.py": other.format(True)}, "--lf", cache=True)
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


def test_pytest_lf_keeps_the_collection_error_of_a_class_in_a_run_that_continues(pytester, monkeypatch):
    """The input of review 15 of #534. With --continue-on-collection-errors, the collection of a class fails, and a test
    of another file fails. The cache of pytest must hold the class and the test. After a correction of the 2, --lf runs
    the class and finds its failed test. --lf leaves out test_ok, which passed: with an empty cache it runs all the
    tests."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    shutil.copy(RUNNER.parents[1] / "pytest.ini", pytester.path)
    text = "import pytest\n\n\nclass TestA:\n    @pytest.mark.parametrize('x', [1])\n    def test_hidden(self{}):\n" \
           "        assert False\n"
    other = "def test_b():\n    assert {}\n\n\ndef test_ok():\n    pass\n"
    run(pytester, monkeypatch, {"test_a.py": text.format(""), "test_b.py": other.format(False)},
        "--continue-on-collection-errors", cache=True).assert_outcomes(passed=1, failed=1, errors=1)
    result = run(pytester, monkeypatch, {"test_a.py": text.format(", x"), "test_b.py": other.format(True)}, "--lf",
                 cache=True)
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


# The helpers of the files of the small suites below. Flag files of the test folder give the order of the events, not
# the time. flag(name, text): a flag in one step (a rename), thus another worker never reads a part of its text.
# wait_for(pattern): the test waits for a flag. after_next_request(request, name): the worker of the test
# writes its pid in the flag name after its next request for a task, when the main process has read the request: then no
# byte of the pipe stays unread (TIOCOUTQ). On a system with no TIOCOUTQ for a socket (not Linux), the flag comes at
# once: the tests pass, but they do not prove the wait. A wait that does not end in 120 s fails its test, and a worker
# ends after 120 s: a fault of the runner then fails the test and does not stop the suite.
WAIT = """
        import fcntl
        import os
        import struct
        import termios
        import threading
        import time
        from pathlib import Path

        FLAGS = Path(__file__).parent
        threading.Timer(120, os._exit, (9,)).start()

        def flag(name, text=""):
            (FLAGS / f".{name}").write_text(text)
            os.replace(FLAGS / f".{name}", FLAGS / name)

        def until(condition, what):
            end = time.monotonic() + 120
            while not condition():
                assert time.monotonic() < end, f"no {what} in 120 s"
                time.sleep(0.001)

        def wait_for(pattern, not_mine=False):
            until(lambda: [f for f in FLAGS.glob(pattern) if not (not_mine and f.name.endswith(f"-{os.getpid()}"))],
                  f"flag {pattern}")

        def after_next_request(request, name):
            conn = request.config.pluginmanager.get_plugin("cf-sender").conn

            def send(message):
                type(conn).send(conn, message)
                if message[0] == "next":
                    del conn.send
                    try:
                        until(lambda: not struct.unpack("i", fcntl.ioctl(conn, termios.TIOCOUTQ, bytes(4)))[0],
                              "read of the request")
                    except OSError:
                        pass
                    flag(name, str(os.getpid()))
            conn.send = send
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
    """2 GPU workers collect one file each. Only the first GPU worker may run the large GPU group of each file. It asks
    for its next group before test_large, and it has none. The second worker collects its file until the main process
    has read this request: thus the first worker must wait, and not end."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    file = WAIT + """
        import pytest

        (FLAGS / f"collected-{os.getpid()}").touch()
        wait_for("collected-*", not_mine=True)
        FIRST = os.getpid() == min(int(f.name.split("-")[1]) for f in FLAGS.glob("collected-*"))   # the first worker
        if not FIRST:
            wait_for("first-asked")

        @pytest.mark.gpu
        def test_small(request):
            if FIRST:
                after_next_request(request, "first-asked")

        @pytest.mark.gpu
        @pytest.mark.group("large", large=True)
        def test_large():
            pass
        """
    result = run(pytester, monkeypatch, {"test_speed.py": file, "test_kernels.py": file})
    result.assert_outcomes(passed=4)
    assert result.ret == 0


@pytest.mark.group("gpu-file")
@pytest.mark.parametrize("gpu_worker_stops", [False, True])
def test_a_cpu_worker_waits_while_a_gpu_file_is_in_the_queue(gpu_worker_stops, pytester, monkeypatch):
    """1 GPU worker and 1 CPU worker. The CPU worker asks for its next task while the GPU worker runs test_speed.py,
    and test_kernels.py is in the queue: only the GPU worker can take this file, and its CPU test then goes to the CPU
    worker. test_gpu waits until the main process has read the request of the CPU worker. The CPU worker must wait.
    When the GPU worker stops, no live worker can take test_kernels.py: the CPU worker ends, and the queue check fails
    the suite (no deadlock)."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    monkeypatch.setenv("CF_TEST_GPU_WORKERS", "1")
    result = run(pytester, monkeypatch, {"test_speed.py": WAIT + f"""
        import pytest

        @pytest.mark.gpu
        def test_gpu():
            wait_for("cpu-asked")
            if {gpu_worker_stops}:
                os._exit(3)

        @pytest.mark.gpu
        def test_gpu_last():
            pass
        """, "test_kernels.py": WAIT + """
        import pytest

        @pytest.mark.gpu
        def test_gpu():
            pass

        def test_cpu():
            assert (FLAGS / "cpu-asked").read_text() == str(os.getpid())   # the CPU worker runs it
        """, "test_a.py": WAIT + """
        def test_a(request):
            after_next_request(request, "cpu-asked")

        def test_a_last():
            pass
        """})
    if gpu_worker_stops:
        result.assert_outcomes(passed=2, failed=3)
        result.stdout.fnmatch_lines(["*stopped (exit code 3) in this test*",
                                     "*1 file or group of tests did not run: tests/test_kernels.py*"])
    else:
        result.assert_outcomes(passed=6)
    assert result.ret == int(gpu_worker_stops)


@pytest.mark.group("limit")
@pytest.mark.parametrize("option, failures, ignores_sigterm", [("-x", 1, False), ("--maxfail=2", 2, False),
                                                               ("-x", 1, True)])
def test_the_limit_of_failures_stops_the_workers_at_once(option, failures, ignores_sigterm, pytester, monkeypatch):
    """At the limit of -x or --maxfail, the main process stops the workers, and no new test starts. test_b_waits runs in
    the other worker at the first failure. Without the stop, test_a_last runs after the failures, then test_b_waits
    ends and test_b_next runs. SIGTERM ends test_b_waits at once. A worker that ignores SIGTERM sees the end of its
    pipe, writes its flag 0.2 s later, and its next send stops it: the main process waits for it (STOP_SECONDS, 5 s)
    before SIGKILL."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_a.py": WAIT + """
        def test_fails():
            wait_for("b-waits")
            assert False

        def test_fails_again():
            assert False

        def test_a_last():
            (FLAGS / "a-last").touch()
        """, "test_b.py": WAIT + f"""
        import signal

        def test_b_waits(request):
            if {ignores_sigterm}:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (FLAGS / "b-waits").touch()
            pipe = request.config.pluginmanager.get_plugin("cf-sender").conn
            until(lambda: (FLAGS / "a-last").exists() or pipe.poll(), "flag a-last or the end of the pipe")
            time.sleep(0.2)
            (FLAGS / "b-ended").touch()

        def test_b_next():
            pass
        """}, option)
    result.assert_outcomes(failed=failures)
    result.stdout.fnmatch_lines([f"*stopping after {failures} failures*"])
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert (pytester.path / "tests" / "b-ended").exists() == ignores_sigterm
    assert not (pytester.path / "tests" / "a-last").exists()


@pytest.mark.group("collection")
@pytest.mark.parametrize("options, passed, code", [((), 0, pytest.ExitCode.INTERRUPTED),
                                                   (("--continue-on-collection-errors",), 3,
                                                    pytest.ExitCode.TESTS_FAILED)])
def test_a_collection_error_stops_the_run_as_in_pytest(options, passed, code, pytester, monkeypatch):
    """The collection of test_a.py fails while test_b_waits runs in the other worker. By default, the run stops at once,
    as in pytest: test_c does not run, and test_b_waits does not end. With --continue-on-collection-errors, the other
    tests run. In each case, the exit code is not 0."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_a.py": WAIT + """
        wait_for("b-waits")
        raise ImportError("a collection error")
        """, "test_b.py": WAIT + """
        def test_b_waits():
            (FLAGS / "b-waits").touch()
            wait_for("c-runs")

        def test_b_next():
            pass
        """, "test_c.py": WAIT + """
        def test_c():
            (FLAGS / "c-runs").touch()
        """}, *options)
    result.assert_outcomes(passed=passed, errors=1)
    assert result.ret == code


@pytest.mark.group("closed")
def test_a_worker_that_exits_while_it_waits_gives_its_task_back(pytester, monkeypatch):
    """The worker of test_a.py closes the read side of its pipe, then asks for its next task: the send of test_c.py
    fails, as for a worker that exits while it waits. The main process puts test_c.py back in the queue, and the end of
    the pipe reports the worker as failed. The other worker waits for the end of that worker, then runs test_c.py."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_a.py": WAIT + """
        import socket

        def test_closes_the_read_side(request):
            pipe = socket.socket(fileno=os.dup(request.config.pluginmanager.get_plugin("cf-sender").conn.fileno()))
            pipe.shutdown(socket.SHUT_RD)
            pipe.close()
            flag("closed", str(os.getpid()))

        def test_after():
            pass
        """, "test_b.py": WAIT + """
        def gone(pid):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False

        def test_b_waits():
            wait_for("closed")
            until(lambda: gone(int((FLAGS / "closed").read_text())), "end of the worker of test_a.py")

        def test_b_last():
            pass
        """, "test_c.py": """
        def test_c():
            pass
        """})
    result.assert_outcomes(passed=4, failed=2)
    result.stdout.fnmatch_lines(["*stopped (exit code 1)", "*1 of the 5 collected tests gave no result*"])
    assert result.ret == 1


@pytest.mark.group("exit-0")
@pytest.mark.parametrize("where, failed, line", [
    ("collection", 1, "*stopped (exit code 0) in the collection of tests/test_a.py*"),
    ("test", 2, "*stopped (exit code 0) in this test*")], ids=["collection", "test"])
def test_a_worker_that_exits_with_the_code_0_in_its_work_fails_the_suite(where, failed, line, pytester, monkeypatch):
    """The worker of test_a.py exits with the code 0 while it collects the file, or in its first test (then test_last
    gives no result). It asks for no task before: the other worker runs test_b.py. The main process reports the file or
    the test as failed."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    exits = ("os._exit(0)" if where == "collection" else
             "def test_exits():\n    os._exit(0)\n\ndef test_last():\n    pass")
    result = run(pytester, monkeypatch, {"test_a.py": f"import os\n\n{exits}\n",
                                         "test_b.py": "def test_b():\n    pass\n"})
    result.assert_outcomes(passed=1, failed=failed)
    result.stdout.fnmatch_lines([line])
    assert result.ret == 1


@pytest.mark.group("ignore")
@pytest.mark.parametrize("option, file", [("--ignore=tests/test_speed.py", "test_speed.py"),
                                          ("--ignore-glob=*/test_spe*.py", "test_speed.py"),
                                          ("--ignore=tests/sub", "sub/test_speed.py")])
def test_a_file_that_pytest_ignores_does_not_run(option, file, pytester, monkeypatch):
    """The input of review 5 of #534: -k selects the test of the ignored file only. As in pytest, no test runs, and the
    exit code is 5. An ignored folder ignores its files."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {file: "def test_a_head_run_takes_segments_that_grow():\n    pass\n",
                                         "test_b.py": "def test_b():\n    pass\n"},
                 option, "-k", "test_a_head_run_takes_segments_that_grow")
    result.assert_outcomes()
    assert result.ret == pytest.ExitCode.NO_TESTS_COLLECTED


@pytest.mark.group("skips")
def test_the_skips_of_a_module_count_in_the_summary(pytester, monkeypatch):
    """pytest.skip(allow_module_level=True) and pytest.importorskip skip a file in its collection, as in pytest."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {
        "test_a.py": "import pytest\n\npytest.skip('no GPU', allow_module_level=True)\n",
        "test_b.py": "import pytest\n\npytest.importorskip('a_module_that_is_not_installed')\n",
        "test_c.py": "def test_c():\n    pass\n"})
    result.assert_outcomes(passed=1, skipped=2)
    assert result.ret == 0


@pytest.mark.group("sigkill")
def test_a_worker_that_ignores_sigterm_gets_sigkill_after_the_stop_time(pytester, monkeypatch):
    """At the limit of -x, test_b_waits ignores SIGTERM and makes no call on its pipe: SIGTERM and the end of the pipe
    do not stop it. The main process sends SIGKILL after STOP_SECONDS (0.05 s here, 5 s by default). Without SIGKILL,
    the worker writes the flag no-sigkill after 60 s and exits. test_fails is not the last test of its file: its worker
    asks for no task before it, thus the other worker runs test_b.py."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    monkeypatch.setenv("CF_TEST_STOP_SECONDS", "0.05")
    result = run(pytester, monkeypatch, {"test_a.py": WAIT + """
        def test_fails():
            wait_for("b-waits")
            assert False

        def test_a_last():
            pass
        """, "test_b.py": WAIT + """
        import signal

        def test_b_waits():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            threading.Timer(60, lambda: ((FLAGS / "no-sigkill").touch(), os._exit(9))).start()
            (FLAGS / "b-waits").touch()
            threading.Event().wait()
        """}, "-x")
    result.assert_outcomes(failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert not (pytester.path / "tests" / "no-sigkill").exists()


@pytest.mark.group("own-limit")
@pytest.mark.parametrize("option, failures", [("-x", 1), ("--maxfail=2", 2)])
def test_a_worker_starts_no_test_after_the_limit_of_its_own_failures(option, failures, pytester, monkeypatch):
    """The worker of test_a.py ignores SIGTERM, and its sends after the limit of its own session do not fail: thus it
    goes on as with a slow main process. It writes a flag when it asks for a task or starts a test after this limit. It
    must stop at its limit."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_a.py": WAIT + """
        import signal

        def test_fails(request):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            conn = request.config.pluginmanager.get_plugin("cf-sender").conn

            def send(message):
                if not request.session.shouldfail:
                    return type(conn).send(conn, message)
                if message[0] in ("next", "start"):
                    (FLAGS / "after-the-limit").write_text(str(message))
                try:   # at the limit, the main process closes the pipe
                    type(conn).send(conn, message)
                except OSError:
                    pass
            conn.send = send
            assert False

        def test_fails_again():
            assert False

        def test_next():
            pass

        def test_last():
            pass
        """}, option)
    result.assert_outcomes(failed=failures)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    assert not (pytester.path / "tests" / "after-the-limit").exists()


@pytest.mark.group("reset")
def test_a_worker_that_exits_with_an_unread_answer_fails_the_suite(pytester, monkeypatch):
    """The worker of test_a.py asks for its next task before test_last, then exits before it reads the answer. The main
    process then reads ECONNRESET on the pipe (Linux), and reports the worker as failed."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_a.py": """
        import os

        def test_first(request):
            conn = request.config.pluginmanager.get_plugin("cf-sender").conn

            def send(message):
                type(conn).send(conn, message)
                if message[0] == "next":
                    conn.poll(120)   # the answer is in the pipe
                    os._exit(3)
            conn.send = send

        def test_last():
            pass
        """})
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(["*stopped (exit code 3)*", "*1 of the 2 collected tests gave no result*"])
    assert result.ret == 1


@pytest.mark.group("ids")
def test_a_group_with_other_tests_in_the_next_worker_fails_the_session(pytester, monkeypatch):
    """The parameter of test_b changes with the process, as a list that reads torch.cuda.is_available(). The worker that
    collects the file first runs the group a until a second process collects the file, and this process gets the group b
    with another parameter. The counts of the tests are equal, thus only the test ids show the change."""
    monkeypatch.setenv("CF_TEST_WORKERS", "2")
    result = run(pytester, monkeypatch, {"test_c.py": WAIT + """
        import pytest

        (FLAGS / f"collected-{os.getpid()}").touch()

        @pytest.mark.group("a")
        def test_a():
            wait_for("collected-*", not_mine=True)

        @pytest.mark.group("a")
        def test_a_last():
            pass

        @pytest.mark.group("b")
        @pytest.mark.parametrize("pid", [os.getpid()])
        def test_b(pid):
            pass
        """})
    result.stdout.fnmatch_lines(["*1 file or group of tests did not run: tests/test_c.py (the group b)*"])
    assert result.ret == 1
