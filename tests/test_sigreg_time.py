"""SIGReg on the time axis (#528, train.py --sigreg-t). For each row and channel, the real latents of h are the samples
of one statistic of loss.sigreg. The term is the mean of the statistics over the rows and the channels with 2 real
latents or more. It reads the projections of SIGReg on h, thus it draws no random number of its own. The tests run the
torch code on the CPU, in float64: the loop of the reference then agrees to 1e-12. tests/test_kernels.py checks the
fused kernels against the torch code.

The model of the steps (#534): width 8, 1 head, 1 layer in each stack, 2 rows of 3 patches (WINDOW). Thus a
row holds 3 latents, and a statistic of the term needs 2 or more."""
import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import train  # noqa: E402

B, T, C, K = 4, 12, 2, 8
# A tiny model of the query tokens on random rows, with no teacher.
WINDOW, ROWS = 48, 2
TINY = ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--teacher", "none", "--width", "8", "--heads",
        "1", "--encoder-layers", "1", "--forecaster-layers", "1", "--window", str(WINDOW), "--device", "cpu"]


def latents(seed=0):
    """(h [B, T, C, K] in float64, pad). Row 0, channel 0: left padding. Row 1, channel 1: no real latent. Row 2,
    channel 0: 1 real latent. Row 3, channel 1: padding inside the row. Each padded latent is NaN: no term reads it."""
    g = torch.Generator().manual_seed(seed)
    h = 3.0 * torch.randn(B, T, C, K, generator=g, dtype=torch.float64)
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :5, 0] = True
    pad[1, :, 1] = True
    pad[2, 1:, 0] = True
    pad[3, ::3, 1] = True
    return h.masked_fill(pad[..., None], float("nan")), pad


def loop(h, pad, a):
    """The reference: the mean of loss.sigreg on each row and channel alone, with 2 real latents or more, with the
    projections a."""
    stats = [L.sigreg(h[b:b + 1, :, c:c + 1], pad[b:b + 1, :, c:c + 1], a=a)
             for b in range(h.shape[0]) for c in range(h.shape[2]) if int((~pad[b, :, c]).sum()) >= 2]
    return torch.stack(stats).mean()


@pytest.mark.parametrize("chunk", [2048, 40])
def test_the_term_is_the_mean_of_sigreg_over_the_rows(chunk):
    # chunk 40: 5 times of the 8 rows in a chunk, thus 3 chunks of the 12 times, the last one with 2 times.
    h, pad = latents()
    a = L.projections(h, 64)
    torch.testing.assert_close(L.sigreg_time(h, pad, a=a, chunk=chunk), loop(h, pad, a), rtol=1e-12, atol=0)


def test_the_gradient_is_that_of_the_loop_and_reaches_each_real_latent_of_a_row_with_a_term():
    h, pad = latents()
    a = L.projections(h, 64)
    z, ref = (h.clone().requires_grad_(True) for _ in range(2))
    L.sigreg_time(z, pad, a=a).backward()
    loop(ref, pad, a).backward()
    assert bool(torch.isfinite(z.grad).all())
    torch.testing.assert_close(z.grad, ref.grad, rtol=1e-10, atol=1e-15)
    with_term = ~pad & ((~pad).sum(dim=1, keepdim=True) >= 2)
    reached = z.grad.abs().sum(dim=-1) > 0
    assert bool(reached[with_term].all()) and not reached[~with_term].any()


def test_with_no_row_of_2_real_latents_the_term_is_0():
    h, _ = latents()
    pad = torch.ones(B, T, C, dtype=torch.bool)
    pad[:, 3] = False                                   # 1 real latent in each row
    z = h.nan_to_num(0.0).requires_grad_(True)
    value = L.sigreg_time(z, pad, a=L.projections(h, 64))
    value.backward()
    assert float(value) == 0.0 and float(z.grad.abs().max()) == 0.0


def step(flags):
    """One train.latent_objective of a tiny model on random rows: (the state of the generator after it, the projections
    ``a`` of each call of loss.sigreg and of loss.sigreg_time, the terms)."""
    calls = {"sigreg": [], "sigreg_time": []}
    with pytest.MonkeyPatch.context() as mp:
        for name in calls:
            fn = getattr(L, name)

            def spy(*arguments, fn=fn, name=name, **keywords):
                calls[name].append(inspect.signature(fn).bind(*arguments, **keywords).arguments.get("a"))
                return fn(*arguments, **keywords)
            mp.setattr(L, name, spy)
        args = train.parse_args(TINY + ["--batch-size", str(ROWS)] + flags)
        torch.manual_seed(0)
        model, _ = train.build(args, torch.device("cpu"))
        x = 10.0 + torch.cumsum(torch.randn(ROWS, WINDOW, 1, generator=torch.Generator().manual_seed(1)), dim=1)
        ids = torch.zeros(ROWS, dtype=torch.long)
        torch.manual_seed(2)
        _, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    return torch.get_rng_state(), calls, terms


def test_the_term_reads_the_projections_of_sigreg_on_h_and_draws_no_random_number():
    state_off, calls_off, terms_off = step([])
    state_on, calls_on, terms_on = step(["--sigreg-t", "1"])
    assert not calls_off["sigreg_time"] and "sigreg_t" not in terms_off and "sigreg_t" in terms_on
    assert torch.equal(state_on, state_off)                 # no draw of its own
    (a_e, a_h), (a_t,) = calls_on["sigreg"], calls_on["sigreg_time"]
    assert a_e is None and a_t is a_h                       # SIGReg on e draws its own projections


def test_with_no_sigreg_on_h_the_term_draws_its_projections():
    state_off, calls_off, _ = step(["--sigreg-h", "0"])
    state_on, calls_on, terms_on = step(["--sigreg-h", "0", "--sigreg-t", "1"])
    assert len(calls_off["sigreg"]) == len(calls_on["sigreg"]) == 1 and "sigreg_h" not in terms_on
    assert len(calls_on["sigreg_time"]) == 1 and not torch.equal(state_on, state_off)
