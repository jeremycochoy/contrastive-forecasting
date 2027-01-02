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
