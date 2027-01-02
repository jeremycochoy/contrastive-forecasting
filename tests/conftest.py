"""The runner of the tests (#534): one import of torch, then forked workers that collect their own files.

The main process imports torch, torch._dynamo, the code that most tests read and score.py, one time. Then it forks
WORKERS workers. A worker runs 1 thread of torch, thus the suite takes at most WORKERS cores of the machine. A worker
asks the main process for the next test file, collects it (with its own imports), runs its tests, and sends each
report to the main process, which prints it. A file can split into groups (the group mark): the first worker that
collects the file runs one group, and the main process gives the other groups to the next workers that ask. The
GPU tests (the gpu mark) run in the first GPU_WORKERS workers only, on the GPU with the most free memory
(CF_TEST_GPU_WORKERS: 5 by default when this GPU has MIB_FOR_5_GPU_WORKERS free, else 3). The other workers see no GPU.
The main process does not start CUDA: a fork after the start of CUDA can not use the GPU.

CF_TEST_WORKERS sets the count of all the workers (by default 6 CPU workers and the GPU workers). With 1, with
--doctest-modules and with an option of the cache of pytest (--lf, --ff, --nf, --sw), the tests run in the main
process, in the order of pytest.

TORCHINDUCTOR_VEC_ISA_OK=1 changes no code path on elisa: with and without it, inductor finds AVX2 only (2027-01-01).
"""
import ctypes
import gc
import os
import re
import subprocess
import sys

gc.disable()   # the imports and the tests make many objects: no collection of garbage (gc.freeze before the fork)


def keep_freed_memory():
    """glibc malloc gives no memory with mmap and keeps the freed memory: a new tensor then takes the pages of a freed
    tensor with no page fault. Before, the page faults of the workers took about 60 s of system time (#534). With no
    glibc, no change."""
    libc = ctypes.CDLL(None)
    if hasattr(libc, "gnu_get_libc_version"):
        for option, value in ((-4, 0), (-1, 2 ** 31 - 1), (-2, 64 << 20)):   # M_MMAP_MAX, M_TRIM_THRESHOLD, M_TOP_PAD
            libc.mallopt(option, value)


keep_freed_memory()
THREADS = "1"
# TORCHINDUCTOR_COMPILE_THREADS: torch.compile compiles in the test process, with no pool of compile processes (one
# process for each core of the machine by default). The compiled code is the same.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
    os.environ[_name] = THREADS
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"   # torch.cuda.is_available() reads NVML and does not start CUDA
# TORCHINDUCTOR_VEC_ISA_OK: a compile with a kernel for the CPU (the compiled head has one) does not start a Python
# process that imports torch to check each vector instruction set that the CPU has (2 s of CPU time). The compiler
# then takes the first set that the CPU has, the set that the check gives on a machine whose compiler builds it.
os.environ.setdefault("TORCHINDUCTOR_VEC_ISA_OK", "1")
# torch_xla is not installed. With no GPU, each torch.autocast("cuda") looks for it on disk (5 ms in a training step):
# this entry gives the same answer at once.
sys.modules.setdefault("torch_xla", None)
# One cache of torch.compile and Triton for the tests, in the home folder, when the user sets no folder. Without
# TRITON_CACHE_DIR, the kernels of kernels.py go to the cache of Triton (~/.triton/cache) until torch.compile compiles
# a graph that is not in its cache: then torch.compile sets TRITON_CACHE_DIR to its own folder in /tmp for the rest of
# the process, and the kernels of a later test compile again there (#534). /tmp loses its files at each start.
CACHE = os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                              os.path.join(os.path.expanduser("~"), ".cache", "contrastive-forecasting-tests"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(CACHE, "triton"))


def free_memory():
    """[the free memory of each GPU in MiB], in the order of the PCI bus ids: the order of CUDA_DEVICE_ORDER=PCI_BUS_ID.
    nvidia-smi gives the bus id and the free memory of each GPU with no start of CUDA, in 20 ms. [] with no nvidia-smi
    or no GPU."""
    try:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=10).stdout.splitlines()
        gpus = sorted((tuple(int(part, 16) for part in re.split("[:.]", bus.strip())), int(mib))
                      for bus, mib in (row.split(",") for row in rows if row.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    return [mib for _, mib in gpus]


FREE = free_memory() if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else []   # "": no GPU (the runs of test_runner)
if "CUDA_VISIBLE_DEVICES" not in os.environ and FREE:   # the GPU with the most free memory
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(max(range(len(FREE)), key=FREE.__getitem__))

import fnmatch  # noqa: E402
import multiprocessing.connection  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import py  # noqa: E402  (the path type of the hooks of pytest 6)
import pytest  # noqa: E402
import torch  # noqa: E402
from _pytest.reports import TestReport  # noqa: E402  (pytest.TestReport from pytest 7 on)

torch.set_num_threads(int(THREADS))
import torch._dynamo  # noqa: E402,F401  (torch.optim and torch.utils.checkpoint import it at their first call)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402,F401  (the code that most test files read: data, model, loss, kernels)
# 7 test files import score (with gluonts and gift_eval): one import here, not 0.5 s of CPU time in each worker.
import score  # noqa: E402,F401

def count_of(environ, name, default):
    """The integer value of the variable ``name``, or None for a value that is not an integer (pytest_configure then
    stops the session)."""
    try:
        return int(environ.get(name, default))
    except ValueError:
        return None


def free_mib(free, visible, order):
    """The free memory in MiB of the GPU of the GPU workers: the first GPU of CUDA_VISIBLE_DEVICES (visible), in the
    order ``order`` (CUDA_DEVICE_ORDER). free: the free memory of each GPU in the order of the PCI bus. With another
    order, or a value that is not an index, the GPU with the least free memory. None with no GPU."""
    first = visible.split(",")[0].strip()
    if order == "PCI_BUS_ID" and first.isdigit() and int(first) < len(free):
        return free[int(first)]
    return min(free, default=None)


# 5 GPU workers need 3,500 MiB of free memory on their GPU: in the timing lock they took up to 3,436 MiB (14 runs,
# nvidia-smi every 0.25 s, 2027-01-02), the first GPU worker 1,288 MiB. 3 GPU workers took up to 2,416 MiB.
MIB_FOR_5_GPU_WORKERS = 3500


def counts(environ, free, cores):
    """(the count of workers, the count of GPU workers, the free memory in MiB of their GPU): CF_TEST_WORKERS and
    CF_TEST_GPU_WORKERS of ``environ``, else 6 CPU workers (at most 1 worker for each core), and 5 GPU workers when
    their GPU has MIB_FOR_5_GPU_WORKERS free, else 3. free: the free memory of each GPU in the order of the PCI bus."""
    mib = free_mib(free, environ.get("CUDA_VISIBLE_DEVICES", ""), environ.get("CUDA_DEVICE_ORDER", ""))
    gpu = 5 if mib is not None and mib >= MIB_FOR_5_GPU_WORKERS else 3
    workers = count_of(environ, "CF_TEST_WORKERS", min(6 + gpu, cores))
    return workers, count_of(environ, "CF_TEST_GPU_WORKERS", min(gpu, workers or 1)), mib


# 6 CPU workers and 5 GPU workers: in turns in the timing lock (2027-01-02, 7 pairs on each GPU, a load of 19 to 34),
# 11 workers with 5 GPU workers took 11.7 s on GPU 1 and 13.6 s on GPU 0 (medians), and 9 workers with 3 GPU workers
# 15.4 and 16.4 s, with 7 and 9 s less CPU time. 12 workers with 5 GPU workers took 13.1 s on GPU 1.
WORKERS, GPU_WORKERS, FREE_MIB = counts(os.environ, FREE, os.cpu_count() or 1)
NO_GPU = False   # True in a CPU worker: it sees no GPU and never starts CUDA
# CF_TEST_GPU_MIB: the limit of the memory of the allocator of torch for each GPU worker, in MiB ("800,250": 800 MiB for
# the first GPU worker, 250 for each other one. Empty: no limit. A limit below 1 stops the session). The memory of CUDA
# itself (450 to 480 MiB for each worker) comes on top. A test above its limit fails. Only the first GPU worker runs the
# large groups: the largest test (test_speed, 8 rows of the default model) allocates 648 MiB at its peak.
GPU_MIB = [int(m) for m in os.environ.get("CF_TEST_GPU_MIB", "800,250").split(",") if m]
# The files with GPU tests: a GPU worker collects them, runs their GPU tests, and gives their other tests to the next
# workers that ask. The short GPU group of test_timestral_blocks.py comes first: then the first GPU worker takes the
# large groups of test_kernels.py and test_speed.py, the other GPU workers take the 3 groups that compile and the
# attention group of test_kernels.py, and the 3 files give their CPU tests early. Then the files with the largest
# groups. The workers take these files first.
GPU_FILES = ("test_timestral_blocks.py", "test_speed.py", "test_kernels.py")
FIRST = GPU_FILES + ("test_numbers.py", "test_latent_metrics.py", "test_runner.py", "test_timestral.py", "test_mup.py",
                     "test_schedule.py", "test_covariates.py", "test_init_from.py")
# At the stop of the workers: the time of a worker after SIGTERM, then it gets SIGKILL. A test of the runner sets a
# shorter time with CF_TEST_STOP_SECONDS.
STOP_SECONDS = float(os.environ.get("CF_TEST_STOP_SECONDS", "5"))


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """The marks, and a temporary folder of this session only (--basetemp). The other pytest sessions of the user
    delete the old folders of /tmp/pytest-of-<user>, also a folder of a session that runs."""
    config.addinivalue_line("markers", "gpu: the test needs a GPU, and runs in a GPU worker")
    config.addinivalue_line("markers", "group(name, first=False, large=False): the tests of a file with the same group "
                                       "name run in one worker. first: the group starts first. large: a GPU group "
                                       "with more than 200 MiB of GPU memory, for the first GPU worker only")
    if WORKERS is None or WORKERS < 1:
        raise pytest.UsageError(f"CF_TEST_WORKERS={os.environ.get('CF_TEST_WORKERS')}: give a count of workers of 1 or "
                                "more (1: all the tests in the main process)")
    if GPU_WORKERS is None or not 1 <= GPU_WORKERS <= WORKERS:
        raise pytest.UsageError(f"CF_TEST_GPU_WORKERS={os.environ.get('CF_TEST_GPU_WORKERS')}: give a count of GPU "
                                f"workers from 1 to the count of workers ({WORKERS}). Only a GPU worker runs the GPU "
                                "tests and collects the files of GPU_FILES")
    if any(m < 1 for m in GPU_MIB):
        raise pytest.UsageError(f"CF_TEST_GPU_MIB={os.environ.get('CF_TEST_GPU_MIB')}: give each limit in MiB as a "
                                "count of 1 or more (no value: no limit)")
    if config.option.basetemp is None:
        config.option.basetemp = config.private_basetemp = tempfile.mkdtemp(prefix="cf-tests-")


def header(workers, gpu_workers, mib):
    """The counts of the workers, and the free memory in MiB of the GPU that gives the count of GPU workers. mib is None
    when the runner does not know it: no nvidia-smi, an error of nvidia-smi, or CUDA_VISIBLE_DEVICES="" (no GPU).
    "or more": for a UUID, mib is the least free memory of all the GPUs (free_mib)."""
    memory = "the free memory of the GPU is unknown" if mib is None else f"the GPU has {mib} MiB free or more"
    return (f"runner: {workers} workers, {gpu_workers} GPU workers ({memory}, 5 GPU workers need "
            f"{MIB_FOR_5_GPU_WORKERS} MiB)")


def pytest_report_header(config):
    """The line of header(), with 2 workers or more."""
    return header(WORKERS, GPU_WORKERS, FREE_MIB) if parallel(config) else None


def pytest_unconfigure(config):
    if getattr(config, "private_basetemp", None):
        shutil.rmtree(config.private_basetemp, ignore_errors=True)


@pytest.fixture(autouse=True)
def the_state_of_torch():
    """Each test starts with the state of a new process: 1 thread, the seed 0 and the float32 products of the GPU.
    Thus a test does not read the state that the tests before it in the same worker leave."""
    torch.set_num_threads(int(THREADS))
    if NO_GPU:   # torch.manual_seed also keeps the seed for a later start of CUDA, with a copy of the stack: 0.6 ms
        torch.default_generator.manual_seed(0)
    else:
        torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    yield


# The options of the cache of pytest that select or order the tests of the whole session from the last runs (--lf,
# --ff, --nf, --sw, --sw-skip). A worker collects its own files only: with --lf, it would run each test of a file with
# no failure.
CACHE_OPTIONS = ("lf", "failedfirst", "newfirst", "stepwise", "stepwise_skip")


def parallel(config):
    """True with 2 workers or more. --doctest-modules collects the doctests of each Python file, also of a file that is
    not a test file (units_of), and an option of CACHE_OPTIONS reads the tests of the whole session: then the tests run
    in the main process, as with CF_TEST_WORKERS=1."""
    return (WORKERS > 1 and not config.option.collectonly and not config.getoption("doctestmodules", False)
            and not any(config.getoption(name, False) for name in CACHE_OPTIONS))


def group_key(item):
    """(is a GPU test, the name of the group mark, is a large GPU group): the tests of a file with one key run in one
    worker, in order."""
    mark = item.get_closest_marker("group")
    gpu = item.get_closest_marker("gpu") is not None
    return gpu, mark.args[0] if mark else "", gpu and bool(mark and mark.kwargs.get("large"))


def ignored(config, folder, file):
    """True when pytest does not collect ``file`` of the folder argument ``folder``: pytest_ignore_collect (--ignore,
    --ignore-glob, collect_ignore) ignores the file, or a folder between them."""
    parts = file.relative_to(folder).parts
    return any(config.hook.pytest_ignore_collect(path=py.path.local(folder.joinpath(*parts[:k])), config=config)
               for k in range(1, len(parts) + 1))


def collected(config, path):
    """True for a file that pytest collects in a directory: a Python file of python_files, or a text file of the
    doctests (--doctest-glob, test*.txt by default, as pytest: the name, or the path for a pattern with a /)."""
    if path.suffix == ".py":
        return any(fnmatch.fnmatch(path.name, pattern) for pattern in config.getini("python_files"))
    globs = (config.getoption("doctestglob") or ["test*.txt"]) if config.pluginmanager.has_plugin("doctest") else []
    return any(py.path.local(path).check(fnmatch=glob) for glob in globs)


def units_of(config):
    """The test files of the command, the files of FIRST first. A directory gives its test files (collected) that pytest
    does not ignore. A unit is a tuple of the arguments of one file: the test ids of one file make one unit, thus one
    worker collects them, and their module fixtures start one time, as in one process. A whole file replaces the test
    ids of the same file."""
    units = {}
    for arg in config.args:
        path = Path(config.invocation_params.dir, arg.split("::")[0])
        if path.is_dir():
            for file in sorted(p for p in path.rglob("*") if p.is_file() and collected(config, p)
                               and not ignored(config, path, p)):
                units[file.resolve()] = [str(file)]
        elif "::" not in arg:
            units[path.resolve()] = [arg]
        elif all("::" in a for a in units.setdefault(path.resolve(), [])):
            units[path.resolve()].append(arg)
    rank = {name: k for k, name in enumerate(FIRST)}
    return sorted((tuple(args) for args in units.values()),
                  key=lambda unit: rank.get(Path(unit[0].split("::")[0]).name, len(FIRST)))


class Sender:
    """The plugin of a worker: it sends each report and each warning of a test to the main process."""

    def __init__(self, conn, config):
        self.conn, self.config = conn, config
        self.children = {}   # {a file or a class: its tests and classes, also those that -k or -m leaves out}

    def send(self, kind, report):
        self.conn.send((kind, self.config.hook.pytest_report_to_serializable(config=self.config, report=report)))

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logreport(self, report):
        self.send("report", report)

    @pytest.hookimpl(trylast=True)
    def pytest_collectreport(self, report):
        if report.passed:
            children = [node.nodeid for node in report.result]
            if report.nodeid not in children:   # a class gives its instance, which has the id of the class: the report
                self.children[report.nodeid] = children   # of the instance gives the tests, or the error
        else:   # an error, or a skip of a module (pytest.skip(allow_module_level=True), importorskip)
            self.send("collectreport", report)

    @pytest.hookimpl(trylast=True)
    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        if when == "runtest":
            self.conn.send(("warning", (str(warning_message.message), warning_message.filename,
                                        warning_message.lineno, nodeid, location)))


class Worker:
    """A forked process: it collects the files that the main process gives, and runs their tests."""

    def __init__(self, session, conn, gpu, index):
        self.session, self.conn, self.gpu, self.files = session, conn, gpu, {}
        self.first_gpu, self.limit = index == 0, (GPU_MIB[min(index, len(GPU_MIB) - 1)] if gpu and GPU_MIB else None)
        if not gpu:   # a CPU worker sees no GPU, thus it starts no CUDA (torch counts the GPUs again until CUDA starts)
            global NO_GPU
            os.environ["CUDA_VISIBLE_DEVICES"], NO_GPU = "", True
        else:   # the garbage collector frees the GPU memory of the tensors in reference cycles
            gc.enable()
        config = session.config
        config.pluginmanager.unregister(name="terminalreporter")
        self.sender = Sender(conn, config)
        config.pluginmanager.register(self.sender, "cf-sender")

    def collect(self, unit):
        """The groups {key: [items]} of a file: the groups of the mark group(name, first=True) first, then in the order
        of the items. A worker collects a file one time."""
        if unit not in self.files:
            groups, first = {}, set()
            for item in self.session.perform_collect(list(unit)):
                key, mark = group_key(item), item.get_closest_marker("group")
                groups.setdefault(key, []).append(item)
                if mark is not None and mark.kwargs.get("first"):
                    first.add(key)
            self.files[unit] = {key: groups[key] for key in sorted(groups, key=lambda key: key not in first)}
        return self.files[unit]

    def may_run(self, key):
        """A large GPU group runs in the first GPU worker only: the GPU workers then take at most one large group at a
        time together."""
        return key[0] == self.gpu and (not key[2] or self.first_gpu)

    def next_items(self):
        """The items of the next group that the main process gives, or [] at the end."""
        while True:
            self.conn.send(("next", None))
            task = self.conn.recv()
            if task is None:
                return []
            unit, key, ids = task
            self.sender.children = {}   # the groups message gives the children of its file only
            groups = self.collect(unit)
            if key in groups and [item.nodeid for item in groups[key]] == ids:
                return groups[key]
            if key is not None:   # the collection of this worker gives no group with these tests: the main process
                # reports it. Example: a parameter list that reads torch.cuda.is_available()
                self.conn.send(("lost", (unit, key)))
                continue
            mine = next((k for k in groups if self.may_run(k)), next((k for k in groups if not k[0]), None))
            self.conn.send(("groups", (unit, {k: [item.nodeid for item in groups[k]] for k in groups if k != mine},
                                       sum(len(items) for items in groups.values()), self.sender.children)))
            if mine is not None:
                return groups[mine]

    def run(self):
        """Run the groups that the main process gives. At the limit of -x or --maxfail of its own session, the worker
        stops, as pytest: no new test starts. The main process counts the failures of all the workers, and stops them
        at the limit (SIGTERM). A limit that 2 workers reach together can let a test start in each before SIGTERM."""
        items = self.next_items()
        while items:
            gpu_group = group_key(items[0])[0]
            if gpu_group and not torch.cuda.is_initialized() and torch.cuda.is_available():
                blocking_sync()
            if gpu_group and self.limit and torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(
                    self.limit * 2 ** 20 / torch.cuda.get_device_properties(0).total_memory)
            for k, item in enumerate(items):
                upcoming = self.next_items() if k == len(items) - 1 else None
                nextitem = items[k + 1] if upcoming is None else (upcoming[0] if upcoming else None)
                self.conn.send(("start", (item.nodeid, item.location)))
                item.ihook.pytest_runtest_protocol(item=item, nextitem=nextitem)
                if self.session.shouldfail or self.session.shouldstop:
                    return
            if gpu_group and torch.cuda.is_initialized():   # the cache of the allocator goes back to the GPU
                torch.cuda.empty_cache()
            items = upcoming


def blocking_sync():
    """The CUDA context of the first GPU waits for the GPU with a blocking sync (CU_CTX_SCHED_BLOCKING_SYNC), not with a
    spin of a CPU core. The GPUs of elisa run the jobs of other users, and the spin took about 15 s of CPU time (#534).
    Call it before torch starts CUDA. With no CUDA driver, no change."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return
    device = ctypes.c_int()
    if cuda.cuInit(0) == 0 and cuda.cuDeviceGet(ctypes.byref(device), 0) == 0:
        cuda.cuDevicePrimaryCtxSetFlags_v2(device, 4)


def fork_worker(session, gpu, index):
    """(pid, the connection of the main process) of a new worker: the worker ``index`` of the session."""
    ours, theirs = multiprocessing.connection.Pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        ours.close()
        status = 0
        try:
            Worker(session, theirs, gpu, index).run()
        except BaseException:   # noqa: BLE001 (the main process reports the test of the worker as failed)
            traceback.print_exc()
            status = 1
        finally:
            theirs.close()
            os._exit(status)
    theirs.close()
    return pid, ours


class Workers:
    """The workers of a session, and the files and groups that they still have to run."""

    def __init__(self, session, count):
        self.session, self.config = session, session.config
        # (file, group key, for the GPU workers only, for the first GPU worker only). A file of GPU_FILES goes to a GPU
        # worker.
        self.queue = [(unit, None, Path(unit[0].split("::")[0]).name in GPU_FILES, False)
                      for unit in units_of(self.config)]
        self.pool, self.ended = {}, 0   # the count of the tests that gave their last report
        self.waiting = []   # the connections of the workers that wait for a task
        self.ids = {}   # {(file, group key): the test ids of a group}, from the worker that collected the file first
        self.lost = []   # (file, group key): the groups that the collection of their worker did not give
        # The objects of torch and of the code go out of the collections of the garbage collector, and the workers
        # keep it off: no collection takes 0.16 s in a random test or copies the shared memory pages of the main
        # process.
        gc.freeze()
        # The main process makes the temporary folder: a worker that made it would first delete it, with the folders
        # of the other workers in it.
        self.config._tmp_path_factory.getbasetemp()
        for w in range(count):
            self.start(w)

    def start(self, index):
        gpu = index < GPU_WORKERS
        pid, conn = fork_worker(self.session, gpu, index)
        # test: the test that runs. collects: the file that the worker collects, from its task to its groups.
        self.pool[conn] = {"pid": pid, "gpu": gpu, "first_gpu": index == 0, "test": None, "collects": None}

    def may_take(self, state, task):
        """A CPU worker takes a CPU task only. A large GPU group goes to the first GPU worker only. A GPU worker takes a
        CPU task only when no GPU task can come for it (gpu_task_may_come)."""
        _, _, gpu_only, large = task
        return ((state["gpu"] or not gpu_only) and (state["first_gpu"] or not large)
                and (gpu_only or not state["gpu"] or not self.gpu_task_may_come(state)))

    def gpu_task_may_come(self, state):
        """True while the queue has a GPU task that the GPU worker of ``state`` may take, or while a worker collects a
        file of GPU_FILES: the GPU workers then keep their time for the GPU tests, which wait for the GPU."""
        return (any(task[2] and (state["first_gpu"] or not task[3]) for task in self.queue) or
                any(other["collects"] is not None and Path(other["collects"][0].split("::")[0]).name in GPU_FILES
                    for other in self.pool.values()))

    def next_task(self, state):
        """The index in the queue of the next task of a worker, or None. A GPU worker takes the first GPU task, else the
        first task."""
        order = sorted(range(len(self.queue)), key=lambda k: not self.queue[k][2]) if state["gpu"] else range(
            len(self.queue))
        return next((k for k in order if self.may_take(state, self.queue[k])), None)

    def task_may_come(self):
        """True while another worker collects a file, or while the queue has a file (key None) that a live worker can
        take. The groups of the file can be for a worker with no task: the CPU tests of a GPU file, a large GPU group
        for the first GPU worker. A file that no live worker can take keeps no worker: the queue check then fails the
        suite."""
        live = list(self.pool.values())
        return any(state["collects"] is not None for state in live) or any(
            task[1] is None and self.may_take(state, task) for task in self.queue for state in live)

    def give_tasks(self):
        """Answer the workers that wait. A worker with no task waits while a task may come for it, else it gets None
        and ends. A worker can exit while it waits: then the send fails, the task goes back to the queue, and the end
        of the pipe reports the worker (stopped)."""
        for conn in list(self.waiting):
            state = self.pool[conn]
            k = self.next_task(state)
            if k is None and self.task_may_come():
                continue
            self.waiting.remove(conn)
            task = None if k is None else self.queue.pop(k)
            try:
                conn.send(None if task is None else (*task[:2], self.ids.get(task[:2])))
            except (BrokenPipeError, ConnectionResetError):
                if task is not None:
                    self.queue.insert(k, task)
                continue
            state["collects"] = task[0] if task is not None and task[1] is None else None

    def fail(self, nodeid, location, message):
        """Report a failed test that no worker reported."""
        hook = self.config.hook
        hook.pytest_runtest_logstart(nodeid=nodeid, location=location)
        hook.pytest_runtest_logreport(report=TestReport(nodeid, location, {}, "failed", message, "call"))
        hook.pytest_runtest_logfinish(nodeid=nodeid, location=location)

    def name(self, unit):
        """The arguments of a file, relative to the folder of the command."""
        folder = self.config.invocation_params.dir
        return " ".join(os.path.relpath(arg, folder) if os.path.isabs(arg) else arg for arg in unit)

    def stopped(self, conn):
        """The worker of conn stopped. A stop with an error, and a stop in a test or in the collection of a file (also
        with the code 0), fail the suite: the main process reports a failed test, at the test or at the file."""
        state = self.pool.pop(conn)
        if conn in self.waiting:
            self.waiting.remove(conn)
        _, status = os.waitpid(state["pid"], 0)
        code = os.waitstatus_to_exitcode(status)   # minus the signal number for a signal
        stop = f"the worker {state['pid']} stopped (exit code {code})"
        if state["test"] is not None:
            self.fail(*state["test"], stop + " in this test")
            self.ended += 1
        elif state["collects"] is not None:
            file = self.name(state["collects"])
            self.fail(file, (file, None, file), f"{stop} in the collection of {file}")
        elif code != 0:
            self.fail(f"worker {state['pid']}", ("", None, ""), stop)

    def receive(self, conn):
        state, hook = self.pool[conn], self.config.hook
        try:
            kind, value = conn.recv()
        except (EOFError, ConnectionResetError):   # ECONNRESET: the worker exited with a message that it did not read
            return self.stopped(conn)
        if kind == "next":
            self.waiting.append(conn)
        elif kind == "lost":
            self.lost.append(value)
        elif kind == "groups":
            unit, keys, count, children = value
            state["collects"] = None
            self.ids.update({(unit, key): ids for key, ids in keys.items()})
            self.queue[:0] = [(unit, key, key[0], key[2]) for key in keys]
            self.session.testscollected += count
            self.collected(children)
        elif kind == "start":
            state["test"] = value
            hook.pytest_runtest_logstart(nodeid=value[0], location=value[1])
        elif kind == "report":
            report = hook.pytest_report_from_serializable(config=self.config, data=value)
            hook.pytest_runtest_logreport(report=report)
            if report.when == "teardown":
                state["test"] = None
                self.ended += 1
                hook.pytest_runtest_logfinish(nodeid=report.nodeid, location=report.location)
        elif kind == "collectreport":
            report = hook.pytest_report_from_serializable(config=self.config, data=value)
            hook.pytest_collectreport(report=report)
            if report.failed and not self.config.option.continue_on_collection_errors:   # as pytest: an error stops
                self.session.shouldstop = "1 error during collection"
        elif kind == "warning":
            message, filename, lineno, nodeid, location = value
            hook.pytest_warning_recorded.call_historic(kwargs=dict(
                warning_message=warnings.WarningMessage(message, UserWarning, filename, lineno), when="runtest",
                nodeid=nodeid, location=location))

    def collected(self, children):
        """children: {a file or a class that a worker collected: its tests and classes}. After an error in the collection
        of a file or of a class, the cache of pytest (--lf) holds it as failed. After a good collection, each of its tests
        takes its place, also a test that -k leaves out. The report of each test then takes the test out of the cache, or
        keeps it. A file with no report of its collection (the command gives ids of its tests) stays in the cache, and
        --lf runs the full file. In pytest, the report of a file also puts its classes in the cache, after the reports of
        the classes: no report then takes a class out, and --lf ran the tests of the class only."""
        cache = self.config.pluginmanager.get_plugin("lfplugin")
        parents = [] if cache is None else [node for node in children if node in cache.lastfailed]
        while parents:
            parent = parents.pop()
            cache.lastfailed.pop(parent, None)
            cache.lastfailed.update(dict.fromkeys(children[parent], True))
            parents += [node for node in children[parent] if node in children]

    def stopping(self):
        """True after the limit of -x or --maxfail, or after a collection error."""
        return bool(self.session.shouldfail or self.session.shouldstop)

    def stop(self):
        """Stop the workers at once. Each worker gets SIGTERM, and its pipe closes: a worker that catches SIGTERM (a
        test of the runner) then stops at its next send or receive. A worker that still runs after STOP_SECONDS gets
        SIGKILL. The main process waits for the end of each worker."""
        left = []
        for conn, state in self.pool.items():
            os.kill(state["pid"], signal.SIGTERM)
            conn.close()
            left.append(state["pid"])
        end = time.monotonic() + STOP_SECONDS
        while True:
            left = [pid for pid in left if os.waitpid(pid, os.WNOHANG)[0] == 0]
            if not left or time.monotonic() > end:
                break
            time.sleep(0.01)
        for pid in left:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        self.pool.clear()

    def run(self):
        def interrupt(signum, frame):   # a stop of the command (timeout, kill) also stops the workers
            raise KeyboardInterrupt(f"signal {signum}")
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            while self.pool and not self.stopping():
                for conn in multiprocessing.connection.wait(list(self.pool)):
                    self.receive(conn)
                    if self.stopping():   # no new test starts
                        break
                    self.give_tasks()
        finally:
            signal.signal(signal.SIGTERM, previous or signal.SIG_DFL)   # None: a handler of C code
            self.stop()
        if self.stopping():
            return
        left = [(unit, key) for unit, key, *_ in self.queue] + self.lost
        if left:
            names = [self.name(unit) + ("" if key is None else f" (the group {key[1]})") for unit, key in left]
            self.fail("tests/conftest.py::the_queue", (str(Path(__file__).name), None, "the queue"),
                      f"{len(left)} file or group of tests did not run: " + ", ".join(names))
        missing = self.session.testscollected - self.ended
        if missing:
            self.fail("tests/conftest.py::the_workers", (str(Path(__file__).name), None, "the workers"),
                      f"{missing} of the {self.session.testscollected} collected tests gave no result")


@pytest.hookimpl(tryfirst=True)
def pytest_collection(session):
    """In parallel, the main process collects no file: each worker collects the files that it runs."""
    if parallel(session.config):
        session.items = []
        return True
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    if not parallel(session.config):   # one process: the collection of garbage runs, for a long debug session
        gc.freeze()
        gc.enable()
        return None
    Workers(session, WORKERS).run()
    if session.shouldfail:
        raise session.Failed(session.shouldfail)
    if session.shouldstop:
        raise session.Interrupted(session.shouldstop)
    return True
