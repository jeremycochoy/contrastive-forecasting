"""Each module of the code imports first in a new process. tests/conftest.py imports train first, which hides a fault in
the order of the imports (a circular import, for example). Thus each test removes the modules of the code from
sys.modules, then imports one of them. At its end, sys.modules holds the modules of before the test."""
import importlib
import sys
from pathlib import Path

import pytest

MODULES = sorted(path.stem for path in Path(__file__).resolve().parents[1].glob("*.py"))


@pytest.mark.parametrize("name", MODULES)
def test_each_module_imports_first(name):
    before = {module: sys.modules.pop(module) for module in MODULES if module in sys.modules}
    try:
        importlib.import_module(name)
    finally:
        for module in MODULES:
            sys.modules.pop(module, None)
        sys.modules.update(before)
