"""The 2 sizes that take the most CPU time in a training step of our backbone: the units of the GRU of the patch encoder
(model.GRUEncoder, 128) and the count of the random projections of SIGReg (loss.projections and the 3 SIGReg terms,
1,024). No code path reads their values. sizes(units, projections) sets the 2 defaults of the code in a block, then
sets back the defaults of before the block (also in a block in a block)."""
import contextlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loss  # noqa: E402
import model  # noqa: E402

UNITS, PROJECTIONS = 128, 1024   # the defaults of the code
SIGREG = (loss.projections, loss.sigreg, loss.sigreg_time, loss.sigreg_batch)
# The sizes of the trainings of the test files that import the fixture small_sizes. In each test of these files, 23, 46
# (2 directions), 69 (3 gates) and 37 are no other dimension of a tensor of an ATen op, at 3 other settings of the 2
# sizes: thus a code that mixes 2 dimensions stops or gives other numbers. test_numbers.py keeps 13 and 29 for its
# stored numbers: in 2 tests of the other files, 13 and 29 are other dimensions.
SMALL = 23, 37


def set_default(patch, function, name, value):
    """With ``patch``, set the default of the parameter ``name`` of ``function`` to ``value``."""
    code = function.__code__
    names = code.co_varnames[:code.co_argcount]
    defaults = list(function.__defaults__)
    defaults[names.index(name) - (len(names) - len(defaults))] = value
    patch.setattr(function, "__defaults__", tuple(defaults))


@contextlib.contextmanager
def sizes(units, projections):
    """In the block: the GRU of a new model.GRUEncoder has ``units`` units in each direction, and SIGReg draws
    ``projections`` projections. A backbone of these sizes loads (model.load_backbone) only in such a block."""
    with pytest.MonkeyPatch.context() as patch:
        set_default(patch, model.GRUEncoder.__init__, "hidden", units)
        for function in SIGREG:
            set_default(patch, function, "M", projections)
        yield


@pytest.fixture(scope="module", autouse=True)
def small_sizes():
    """Each test of a file that imports this fixture runs with the sizes SMALL, also its module fixtures."""
    with sizes(*SMALL):
        yield
