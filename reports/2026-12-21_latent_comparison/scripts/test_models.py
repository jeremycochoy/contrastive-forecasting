"""models.py (issue #525): the states of a Timestral model and the proofs of check_timestral, on small random Timestral
models that the tests make: as the released model, and with the conv of our run (timestral_repro, ConvBlock). The tests
need the Timestral code of run.sh (TIMESTRAL_CODE). Without it, they skip.

    python3 -m pytest reports/2026-12-21_latent_comparison/scripts
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# The PYTHONPATH of run.sh: timestral_repro at 24afa22 and the released package timestral.
TIMESTRAL_CODE = (Path("/home/jupyter/cf_runs/cf-525/code/timestral_repro_24afa22"),
                  Path("/home/jupyter/research_runs/timestral_official/timestral/src"))
sys.path[:0] = [str(path) for path in TIMESTRAL_CODE if path.is_dir()]
timestral = pytest.importorskip("timestral")
conv = pytest.importorskip("timestral_repro.conv")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract  # noqa: E402
import models  # noqa: E402

# A small Timestral: 4 blocks, the last one with a time attention, then a variate attention, as the 2 models of #525.
SMALL = dict(patch_size=4, d_model=16, num_heads=2, mlp_hidden_dim=32,
             block_schedule=("time", "time_variate", "time", "time_variate"), quantile_knots=(0.1, 0.5, 0.9),
             block_size=4, context_length=64)
TOKENS = SMALL["context_length"] // SMALL["patch_size"]   # the context tokens of a window


def small_model(kernel=0, schedule=SMALL["block_schedule"], seed=0):
    """A random Timestral of the SMALL configuration: as the released model, or with the conv of kernel ``kernel``. The
    gains of the norms and forecast_query get random values, as after a training."""
    torch.manual_seed(seed)
    config = dict(SMALL, block_schedule=schedule)
    model = (conv.depthwise_conv_(timestral.TimestralModel(conv.ConvConfig(**config, depthwise_conv=kernel))) if kernel
             else timestral.TimestralModel(timestral.TimestralConfig(**config)))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".scale"):
                parameter.uniform_(0.5, 1.5)
            elif name.endswith("forecast_query"):
                parameter.normal_()
    return model.eval()


def windows(n=3, seed=0):
    """[n, context_length] float32: random walks. The first window has 20 values that are not observed on the left (a
    short series), the second one a value that is not observed inside."""
    x = np.random.default_rng(seed).normal(size=(n, SMALL["context_length"])).cumsum(axis=1).astype(np.float32)
    x[0, :20], x[1, 40] = np.nan, np.nan
    return torch.from_numpy(x)


def reference_states(model, x):
    """The states of the last context token from other hooks: the output of each block, the input of the time attention
    of the last block, and out_norm of the output of the last block. Also time_norm of the input of the last block,
    with no conv."""
    blocks, attention, last = [], [], model.transformer.layers[-1]
    time = [attn for attn in last.attns if attn.is_time][0]
    hooks = [block.register_forward_hook(lambda m, args, y: blocks.append(y)) for block in model.transformer.layers]
    hooks.append(time.register_forward_pre_hook(lambda m, args: attention.append(args[0])))
    with torch.no_grad():
        models.forecast(model, x)
        for hook in hooks:
            hook.remove()
        token = TOKENS - 1
        states = [y[:, token] for y in blocks[:-1]] + [attention[0][:, token], blocks[-1][:, token],
                                                        model.transformer.out_norm(blocks[-1][:, token])]
        return torch.stack(states, dim=1), models.time_norm(last)(blocks[-2])[:, token]


@pytest.mark.parametrize("kernel, schedule, norm_of_the_input", [(0, SMALL["block_schedule"], True),
                                                                 (3, SMALL["block_schedule"], False),
                                                                 (0, ("time", "time", "variate_time"), False)])
def test_the_states_follow_the_pass_with_the_latent_at_the_input_of_the_last_time_attention(kernel, schedule,
                                                                                            norm_of_the_input):
    """The latent: the output of the norm of the time attention of the last block, which is the input of its keys and
    values. With no conv and the time attention first, it is the norm of the input of the block. With the conv of our
    run, the norm reads the output of the conv. In a block variate_time, it reads the output of the variate attention."""
    model, x = small_model(kernel, schedule), windows()
    states = models.timestral_states(model, x)
    names, latent = models.state_names("Timestral, our run", states.shape[1])
    expected, norm_of_input = reference_states(model, x)
    assert states.shape == (3, len(schedule) + 2, SMALL["d_model"]) and names.index(latent) == len(schedule) - 1
    torch.testing.assert_close(states, expected, rtol=0, atol=0)
    assert torch.equal(states[:, len(schedule) - 1], norm_of_input) == norm_of_the_input


def test_the_time_norm_is_the_norm_of_the_time_attention_of_its_block():
    model = small_model(schedule=("time", "variate_time"))
    first, last = model.transformer.layers
    assert models.time_norm(first) is first.attn_norms[0]
    assert models.time_norm(last) is last.attn_norms[1] and last.attns[1].is_time
    with pytest.raises(ValueError, match="time attention"):
        models.time_norm(small_model(schedule=("time", "variate")).transformer.layers[-1])


def test_the_names_give_the_latent_and_label_the_states_that_feed_no_forecast():
    names, latent = models.state_names("L_align", 7)
    assert names == [f"layer {i}" for i in range(1, 7)] + ["h"] and latent == "h"
    names, latent = models.state_names("Timestral-5M, released", 10)
    assert names[:7] == [f"block {i}" for i in range(1, 8)] and latent == names[7] == "block 8 time-attention norm"
    assert names[8:] == [f"block 8, {models.NO_FORECAST}", f"out_norm, {models.NO_FORECAST}"]
    assert [name for name in names if models.NO_FORECAST in name] == names[8:]


@pytest.mark.parametrize("kernel", [0, 3])
def test_the_proofs_pass_on_the_last_context_token_and_the_latent(kernel):
    proofs = models.check_timestral(small_model(kernel), windows())
    assert list(proofs) == list(models.PROOFS) and models.failed_proofs(proofs) == []
    assert proofs["noise after the last block"] == 0.0   # the forecast does not change at all


@pytest.mark.parametrize("shift, proof", [(-1, "another last patch"), (1, "another forecast_query")])
def test_the_proofs_fail_on_a_wrong_token(monkeypatch, shift, proof):
    """The token before the last context token does not read the last patch. The first query token reads
    forecast_query."""
    token = models.last_context_token
    monkeypatch.setattr(models, "last_context_token", lambda model, x: token(model, x) + shift)
    assert models.failed_proofs(models.check_timestral(small_model(), windows())) == [proof]


def test_the_proofs_fail_on_a_state_that_no_forecast_reads(monkeypatch):
    """The norm of the variate attention of the last block feeds only the context tokens of that block. Noise on it does
    not change the forecast."""
    monkeypatch.setattr(models, "time_norm", lambda block: block.attn_norms[1])
    assert models.failed_proofs(models.check_timestral(small_model(), windows())) == ["noise on the latent"]


def test_the_failed_proofs_read_the_bound_of_each_proof():
    passing = {"more query tokens": 0.0, "another forecast_query": models.CHECK_LIMIT, "another last patch": 1.0,
               "noise after the last block": 0.0, "noise on the latent": 2 * models.CHANGE_FLOOR}
    assert models.failed_proofs(passing) == []
    failing = {**passing, "more query tokens": 2 * models.CHECK_LIMIT, "noise on the latent": models.CHANGE_FLOOR,
               "another last patch": float("nan")}
    assert models.failed_proofs(failing) == ["more query tokens", "another last patch", "noise on the latent"]


def test_the_extraction_logs_the_proofs_and_stops_when_one_fails(monkeypatch, capsys):
    loaded = {name: (small_model(kernel), None) for name, kernel in zip(models.TIMESTRAL_RUNS, (3, 0))}
    out = extract.check(loaded, windows().numpy(), torch.device("cpu"))
    log = capsys.readouterr().out
    assert list(out) == list(models.TIMESTRAL_RUNS) and all(list(proofs) == list(models.PROOFS) for proofs in out.values())
    assert all(f"{name}: {proof}" in log for name in models.TIMESTRAL_RUNS for proof in models.PROOFS)
    monkeypatch.setattr(models, "time_norm", lambda block: block.attn_norms[1])
    with pytest.raises(SystemExit, match="noise on the latent"):
        extract.check(loaded, windows().numpy(), torch.device("cpu"))
