"""The generator of the GPU in a save and in a --resume (#513). On a GPU, the sign flips, the mixup partners and the
projections of SIGReg draw from this generator. Each save keeps its state, and a --resume continues from this state.
With --reseed-gpu, or from a save with no such state, the generator starts again from --seed. The trainings run on the
CPU with the GPU hidden: a torch.Generator takes the place of the generator of the GPU."""
import contextlib
import itertools
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402
import train  # noqa: E402

# 3 steps of a small model on synthetic rows only, with the mixup at each step and a save of step 1. A row has 48
# values (3 patches) and forecast blocks of 1 or 2 patches: thus the forecast blocks of the draw of the CPU generator
# change the weights (at 2 patches, each block has 1 patch). The checks read the generators and the weights, and no
# value of the window. 2 steps after the save show that the resumed run continues the draws of the run with no stop.
# (Before #534: 5 steps of 256 values and a save of step 2.)
RUN = ("--arch timestral --query-tokens --window 48 --forecast-block 2 --width 32 --heads 2 --encoder-layers 1 "
       "--forecaster-layers 1 "
       "--batch-size 8 --arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --mixup-p 1 --seed 3 "
       "--steps 3 --warmup 1 --save-at 1 --device cpu --run-name t").split()
STEPS, SAVED = 3, 1          # --steps, and the step of the save t_0k.pth


class Stop(Exception):
    """The runner stops the trainer after a save."""


@pytest.fixture(scope="module")
def rows():
    """The rows of each step of each run: the first batch of the stream of RUN. The stream draws from numpy only, thus
    the patches of on_a_gpu do not change these rows."""
    return next(data.batches(8, "timestral", 0.25, 0.375, 0.375, 0, seed=3, window=48))


@contextlib.contextmanager
def on_a_gpu(rows):
    """The state of the GPU generator at the start of each step (a list). A draw that gives a device comes from this
    generator, as on a GPU. The other draws come from the generator of the CPU. All the steps read the same rows, thus
    only the generators can change the weights of a resume."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        gpu, generator, seen = torch.device("cuda:1"), torch.Generator(), []
        generators = {gpu: generator}                # a call for another device gives an error
        monkeypatch.setattr(torch.cuda, "manual_seed_all", generator.manual_seed)
        monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: generators[device].get_state())
        monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: generators[device].set_state(state))
        # The run is on the CPU. Its 2 functions for the generators get cuda:1 in place of the CPU.
        place, states, restore = {torch.device("cpu"): gpu}, train.generator_states, train.restore_generators
        monkeypatch.setattr(train, "generator_states", lambda device: states(place[device]))
        monkeypatch.setattr(train, "restore_generators",
                            lambda state, device, *args: restore(state, place[device], *args))

        def on_the_gpu(draw):
            return lambda *size, device=None, **k: draw(*size, **k, generator=None if device is None else generator)
        for name in ("rand", "randn", "randperm"):
            monkeypatch.setattr(torch, name, on_the_gpu(getattr(torch, name)))
        flip = train.sign_flip
        monkeypatch.setattr(data, "batches", lambda *args, **kwargs: itertools.repeat(rows))

        def first_draw_of_the_step(x):
            seen.append(generator.get_state().tolist())
            return flip(x)
        monkeypatch.setattr(train, "sign_flip", first_draw_of_the_step)
        yield seen


@pytest.fixture
def gpu_states(rows):
    with on_a_gpu(rows) as seen:
        yield seen


def run(folder, gpu_states, *flags):
    """The GPU states of the steps of a run. Its last weights are in <folder>/t_final.pth."""
    gpu_states.clear()
    train.main(RUN + ["--save-dir", str(folder), *flags])
    return gpu_states[:]


@pytest.fixture(scope="module")
def whole(rows, tmp_path_factory):
    """(the GPU states of the steps, the folder) of the run with no stop and no flag. The first test resumes its save.
    The test of the old save changes a copy of it. Before #534, each of the 2 tests made this run."""
    folder = tmp_path_factory.mktemp("whole")
    with on_a_gpu(rows) as seen:
        return run(folder, seen), folder


def test_a_resume_gives_the_gpu_draws_and_the_weights_of_a_run_with_no_stop(whole, gpu_states, tmp_path, capsys):
    states, folder = whole
    assert len(states) == STEPS and all(a != b for a, b in itertools.combinations(states, 2))
    again = run(tmp_path / "again", gpu_states, "--resume", str(folder / "t_0k.pth"))
    weights, resumed = (torch.load(f / "t_final.pth") for f in (folder, tmp_path / "again"))
    assert again == states[SAVED:] and all(torch.equal(resumed[k], weights[k]) for k in weights)
    assert "the GPU generator continues from the save" in capsys.readouterr().out


@pytest.mark.parametrize("flags, old_save", [(["--reseed-gpu"], False), ([], True)])
def test_the_gpu_generator_starts_again_from_the_seed(flags, old_save, whole, gpu_states, tmp_path, capsys):
    """With --reseed-gpu, and from a save of the code before this state. A new run also accepts --reseed-gpu: the run
    scripts give the same flags at each start. The first start stops after its save of step 1, as in the stop loop of
    the runner. The test reads only the first GPU state of this run and its save. The old save is a copy of the save of
    the run with no flag (``whole``), with no state of the GPU generator. (pytest makes the module fixture ``whole``
    before ``gpu_states``: the patches of the 2 do not nest.)"""
    if old_save:
        states, folder = whole
        save = Path(shutil.copy(folder / "t_0k.pth", tmp_path / "t_0k.pth"))
        state = torch.load(folder / "t_0k_optimizer.pth", weights_only=False)
        del state["rng_state_cuda"]
        torch.save(state, tmp_path / "t_0k_optimizer.pth")
    else:
        save_of_the_step = train.save

        def save_and_stop(*args):
            save_of_the_step(*args)
            raise Stop
        with pytest.MonkeyPatch.context() as patch, pytest.raises(Stop):
            patch.setattr(train, "save", save_and_stop)
            run(tmp_path / "whole", gpu_states, *flags)
        states, save = gpu_states[:], tmp_path / "whole" / "t_0k.pth"
        assert len(states) == SAVED
    again = run(tmp_path / "again", gpu_states, *flags, "--resume", str(save))
    assert again[0] == states[0] == torch.Generator().manual_seed(3).get_state().tolist()
    assert "the GPU generator starts again from --seed" in capsys.readouterr().out
