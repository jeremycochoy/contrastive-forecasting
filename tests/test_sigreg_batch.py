"""SIGReg on the batch axis (#528, train.py --sigreg-batch). For each patch, the real latents of h of all the rows and
channels of the batch are the samples of one statistic of loss.sigreg. The term is the mean of the statistics over the
patches with 2 real latents or more. It reads the projections of SIGReg on h, thus it draws no random number of its
own. The tests run the torch code on the CPU, in float64: the loop of the reference then agrees to 1e-12. A torch copy
of kernels.ecf checks the one call of the fused path on the CPU. tests/test_kernels.py checks the fused kernels against
the torch code."""
import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import train  # noqa: E402

B, T, C, K = 5, 7, 2, 8
# A tiny model of the query tokens on random rows of 64 values (4 patches), with no teacher. The query tokens have
# blocks of 1 to 2 patches. The tests of a step read the calls and the generator, not the values of the terms.
TINY = ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--teacher", "none", "--width", "32", "--heads",
        "2", "--encoder-layers", "1", "--forecaster-layers", "1", "--window", "64", "--forecast-block", "2", "--device",
        "cpu"]


def latents(seed=0):
    """(h [B, T, C, K] in float64, pad). Patch 0: no real latent. Patch 1: 1 real latent. Patch 2: one row with no real
    latent. Patch 4: padding at one channel of each row. Each padded latent is NaN: no term reads it."""
    g = torch.Generator().manual_seed(seed)
    h = 3.0 * torch.randn(B, T, C, K, generator=g, dtype=torch.float64)
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[:, 0] = True
    pad[:, 1] = True
    pad[3, 1, 1] = False
    pad[2, 2] = True
    pad[:, 4, 0] = True
    return h.masked_fill(pad[..., None], float("nan")), pad


def loop(h, pad, a):
    """The reference: the mean of loss.sigreg on the latents of each patch alone, with 2 real latents or more, with the
    projections a."""
    stats = [L.sigreg(h[:, t:t + 1], pad[:, t:t + 1], a=a) for t in range(h.shape[1])
             if int((~pad[:, t]).sum()) >= 2]
    return torch.stack(stats).mean()


def ecf_copy(s, step, knots, keep=None):
    """The sums of kernels.ecf in torch: s [M, N], the knots -K step .. K step, the kept columns keep [N]."""
    w = step * torch.arange(-(knots // 2), knots // 2 + 1, dtype=s.dtype)
    weight = (torch.ones(s.shape[1], dtype=torch.bool) if keep is None else keep).to(s.dtype)[:, None]
    ws = s.unsqueeze(-1) * w
    return (torch.cos(ws) * weight).sum(dim=1), (torch.sin(ws) * weight).sum(dim=1)


@pytest.mark.parametrize("chunk", [2048, 21])
def test_the_term_is_the_mean_of_sigreg_over_the_patches(chunk):
    # chunk 21: 3 latents of the 7 patches in a chunk, thus 4 chunks of the 10 latents, the last one with 1 latent.
    h, pad = latents()
    a = L.projections(h, 64)
    torch.testing.assert_close(L.sigreg_batch(h, pad, a=a, chunk=chunk), loop(h, pad, a), rtol=1e-12, atol=0)


def test_the_gradient_is_that_of_the_loop_and_reaches_each_real_latent_of_a_patch_with_a_term():
    h, pad = latents()
    a = L.projections(h, 64)
    z, ref = (h.clone().requires_grad_(True) for _ in range(2))
    L.sigreg_batch(z, pad, a=a).backward()
    loop(ref, pad, a).backward()
    assert bool(torch.isfinite(z.grad).all())
    torch.testing.assert_close(z.grad, ref.grad, rtol=1e-10, atol=1e-15)
    with_term = ~pad & ((~pad).sum(dim=(0, 2), keepdim=True) >= 2)
    reached = z.grad.abs().sum(dim=-1) > 0
    assert bool(reached[with_term].all()) and not reached[~with_term].any()


def test_with_no_patch_of_2_real_latents_the_term_is_0():
    h, _ = latents()
    pad = torch.ones(B, T, C, dtype=torch.bool)
    pad[1, :, 0] = False                                # 1 real latent at each patch
    z = h.nan_to_num(0.0).requires_grad_(True)
    value = L.sigreg_batch(z, pad, a=L.projections(h, 64))
    value.backward()
    assert float(value.detach()) == 0.0 and float(z.grad.abs().max()) == 0.0


def test_one_call_of_the_kernel_gives_the_sums_of_each_patch():
    h, pad = latents()
    keep = ~pad.permute(1, 0, 2).reshape(T, B * C)
    patches = h.permute(1, 0, 2, 3).reshape(T, B * C, K).masked_fill(~keep[..., None], 0.0)
    s = torch.matmul(L.projections(h, 64), patches.transpose(1, 2))      # a padded latent: s = 0
    _, step, omega = L.ecf_knots(K, 17, h)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(L.kernels, "ecf", ecf_copy)
        sums = L.kernel_sums_in_one_call(s, step, 17, keep)
        by_group = L.kernel_sums_by_group(s, step, 17, keep)
    for one_call, each_group, torch_code in zip(sums, by_group, L.group_sums(s, keep, omega)):
        torch.testing.assert_close(one_call, torch_code, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(each_group, torch_code, rtol=1e-12, atol=1e-12)


def test_the_fused_path_with_the_copy_of_the_kernel_gives_the_value_and_the_gradient_of_the_torch_code():
    h, pad = latents()
    a = L.projections(h, 64)
    values = []
    for fused in (False, True):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(L.kernels, "ecf", ecf_copy)
            mp.setattr(L, "fused", lambda *tensors, on=fused: on)
            z = h.clone().requires_grad_(True)
            value = L.sigreg_batch(z, pad, a=a)
            value.backward()
            values.append((value.detach(), z.grad))
    (v0, g0), (v1, g1) = values
    torch.testing.assert_close(v1, v0, rtol=1e-12, atol=0)
    torch.testing.assert_close(g1, g0, rtol=1e-10, atol=1e-15)
    assert float(g1[pad].abs().max()) == 0.0


def step(flags):
    """One train.latent_objective of a tiny model on random rows: (the state of the generator after it, the projections
    ``a`` of each call of loss.sigreg and of loss.sigreg_batch, the terms)."""
    calls = {"sigreg": [], "sigreg_batch": []}
    with pytest.MonkeyPatch.context() as mp:
        for name in calls:
            fn = getattr(L, name)

            def spy(*arguments, fn=fn, name=name, **keywords):
                calls[name].append(inspect.signature(fn).bind(*arguments, **keywords).arguments.get("a"))
                return fn(*arguments, **keywords)
            mp.setattr(L, name, spy)
        args = train.parse_args(TINY + ["--batch-size", "3"] + flags)
        torch.manual_seed(0)
        model, _ = train.build(args, torch.device("cpu"))
        x = 10.0 + torch.cumsum(torch.randn(3, 64, 1, generator=torch.Generator().manual_seed(1)), dim=1)
        ids = torch.zeros(3, dtype=torch.long)
        torch.manual_seed(2)
        _, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    return torch.get_rng_state(), calls, terms


@pytest.fixture(scope="module")
def default_step():
    """step([]): the 3 tests of a step compare their step with this one."""
    return step([])


def test_the_term_reads_the_projections_of_sigreg_on_h_and_draws_no_random_number(default_step):
    state_off, calls_off, terms_off = default_step
    state_on, calls_on, terms_on = step(["--sigreg-batch", "1"])
    assert not calls_off["sigreg_batch"] and "sigreg_batch" not in terms_off and "sigreg_batch" in terms_on
    assert torch.equal(state_on, state_off)                 # no draw of its own
    (a_e, a_h), (a_b,) = calls_on["sigreg"], calls_on["sigreg_batch"]
    assert a_e is None and a_b is a_h                       # SIGReg on e draws its own projections


def test_in_place_of_sigreg_on_h_the_term_draws_the_projections_of_sigreg_on_h(default_step):
    state_h, _, terms_h = default_step
    state_b, calls_b, terms_b = step(["--sigreg-h", "0", "--sigreg-batch", "1"])
    assert len(calls_b["sigreg"]) == 1 and len(calls_b["sigreg_batch"]) == 1
    assert "sigreg_h" not in terms_b and "sigreg_batch" in terms_b and "sigreg_batch" not in terms_h
    assert torch.equal(state_b, state_h)                    # one draw, at the place of the draw of SIGReg on h


def test_with_the_time_axis_and_no_sigreg_on_h_the_2_terms_share_one_draw(default_step):
    # The terms on h of RSphere (#528): SIGReg on the time axis and on the batch axis, with no SIGReg on h.
    state_h, _, _ = default_step
    state, calls, terms = step(["--sigreg-h", "0", "--sigreg-t", "1", "--sigreg-batch", "1"])
    assert sorted(t for t in terms if t.startswith("sigreg")) == ["sigreg_batch", "sigreg_e", "sigreg_t"]
    assert len(calls["sigreg"]) == 1 and len(calls["sigreg_batch"]) == 1
    assert torch.equal(state, state_h)                      # one draw, at the place of the draw of SIGReg on h


def test_the_values_recipe_refuses_the_flag():
    with pytest.raises(SystemExit):
        train.parse_args(["--loss", "values", "--sigreg-batch", "1"])
