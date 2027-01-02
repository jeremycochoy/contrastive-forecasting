"""Each module of the code imports first in a new process. tests/conftest.py imports train first, which hides a fault in
the order of the imports (a circular import, for example). Thus each test forks a child process. The child removes the
modules of the code from sys.modules, then imports one of them. The import is not in the process of the tests: a second
import of kernels.py registers its operators again, and then each later call of the first ones fails (100 tests with
CF_TEST_WORKERS=1)."""
import importlib
import os
import sys
import traceback
from pathlib import Path

import pytest

MODULES = sorted(path.stem for path in Path(__file__).resolve().parents[1].glob("*.py"))


@pytest.mark.parametrize("name", MODULES)
def test_each_module_imports_first(name):
    sys.stderr.flush()
    child = os.fork()
    if child == 0:
        status = 1
        try:
            for module in MODULES:
                sys.modules.pop(module, None)
            importlib.import_module(name)
            status = 0
        except BaseException:   # noqa: BLE001 (the child never runs the code of pytest)
            traceback.print_exc()
            sys.stderr.flush()
        finally:
            os._exit(status)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0, f"import {name} fails: see the captured stderr"
