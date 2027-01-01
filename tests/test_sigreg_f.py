"""SIGReg of f before the sphere (#528, Clean, train.py --sigreg-f-t and --sigreg-f-batch). f: the query tokens of
the training pass after the RMSNorm of the forecaster, before its sphere, with their gradient. The 2 terms are those of
--sigreg-t and --sigreg-batch, over the forecasts of L_align. The tests run the torch code on the CPU.

The model of the steps (#534): width 8, 1 head, 1 layer in each stack, 4 rows of 7 patches (WINDOW). At the RMSNorm
scale 0.05, the 2 terms on f then grow by 2.7 and 2.9 times (the limit is 2). With 2 rows of 3 patches, a row and a
patch each have 2 forecasts: the 2 terms then grow by 1.2 and 1.7 times only, because the statistics of so few latents
stay far from the target at each scale."""
import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import train  # noqa: E402

WINDOW, ROWS = 112, 4
TINY = ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--teacher", "none", "--width", "8", "--heads",
        "1", "--encoder-layers", "1", "--forecaster-layers", "1", "--window", str(WINDOW), "--device", "cpu"]
CLEAN = ["--sigreg-h", "0", "--sigreg-t", "1", "--sigreg-batch", "1", "--sigreg-residual", "1",
         "--residual-before-sphere", "true", "--residual-variance", "0.95"]
F_TERMS = ["--sigreg-f-t", "1", "--sigreg-f-batch", "1"]


def step(flags, norm_scale=1.0):
    """One train.latent_objective of a tiny model: (the generator state after it, the projections of each call of
    loss.sigreg_batch, the terms, the model). ``norm_scale`` multiplies the scale of the RMSNorm of the forecaster."""
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        fn = L.sigreg_batch

        def spy(*arguments, **keywords):
            calls.append(inspect.signature(fn).bind(*arguments, **keywords).arguments.get("a"))
            return fn(*arguments, **keywords)
        mp.setattr(L, "sigreg_batch", spy)
        args = train.parse_args(TINY + ["--batch-size", str(ROWS)] + flags)
        torch.manual_seed(0)
        model, _ = train.build(args, torch.device("cpu"))
        with torch.no_grad():
            model.transformer.forecaster_norm.scale.mul_(norm_scale)
        x = 10.0 + torch.cumsum(torch.randn(ROWS, WINDOW, 1, generator=torch.Generator().manual_seed(1)), dim=1)
        ids = torch.zeros(ROWS, dtype=torch.long)
        torch.manual_seed(2)
        _, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    return torch.get_rng_state(), calls, terms, model


@pytest.fixture(scope="module")
def f_step():
    """(step(CLEAN + F_TERMS), the gradients of the parameters for the 2 terms on f alone): the 3 tests of the 2 terms
    read one step. The backward runs here, thus no test changes the step."""
    state, calls, terms, model = step(CLEAN + F_TERMS)
    (terms["sigreg_f_t"] + terms["sigreg_f_batch"]).backward()
    return (state, calls, terms, model), {n: p.grad for n, p in model.named_parameters()}


def test_the_f_terms_add_2_terms_and_change_no_other_term_and_no_draw(f_step):
    state_off, calls_off, off = step(CLEAN)[:3]
    state_on, calls_on, on = f_step[0][:3]
    assert set(on) - set(off) == {"sigreg_f_t", "sigreg_f_batch"}
    assert torch.equal(state_on, state_off)
    for name in off:
        torch.testing.assert_close(on[name], off[name], rtol=1e-6, atol=1e-7)
    assert len(calls_on) == len(calls_off) + 1 and all(a is calls_on[0] is not None for a in calls_on)


def test_the_f_terms_read_f_before_the_sphere(f_step):
    """The scale of the RMSNorm of the forecaster changes the 2 terms on f. L_align reads f on the sphere: it does not
    change."""
    terms, long = f_step[0][2], step(CLEAN + F_TERMS, norm_scale=0.05)[2]
    torch.testing.assert_close(long["l_align"], terms["l_align"], rtol=1e-4, atol=1e-6)
    for name in ("sigreg_f_t", "sigreg_f_batch"):
        assert torch.isfinite(terms[name]) and float(terms[name]) > 0
        assert float(long[name]) > 2 * float(terms[name])


def test_the_f_terms_give_their_gradient_to_the_forecaster_and_its_norm(f_step):
    grads = f_step[1]
    norm = grads["transformer.forecaster_norm.scale"]
    assert norm is not None and float(norm.abs().max()) > 0
    assert any(g is not None and float(g.abs().max()) > 0 for n, g in grads.items() if n.startswith("transformer.layers."))


@pytest.mark.parametrize("flags", [["--sigreg-f-t", "1"], ["--sigreg-f-batch", "1"],
                                   ["--query-tokens", "--sigreg-f-t", "1", "--latent-sphere", "false"],
                                   ["--query-tokens", "--sigreg-f-batch", "1", "--latent-sphere", "false"]])
def test_the_flags_refuse_no_query_tokens_and_no_sphere(flags):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--rep-weight", "0", "--device", "cpu"] + flags)


@pytest.mark.parametrize("flag", ["--sigreg-f-t", "--sigreg-f-batch"])
def test_the_values_loss_refuses_the_flags(flag):
    train.parse_args(["--loss", "values", "--device", "cpu"])
    with pytest.raises(SystemExit):
        train.parse_args(["--loss", "values", "--device", "cpu", flag, "1"])
