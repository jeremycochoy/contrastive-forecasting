"""SIGReg on the forecast residual (#528, train.py --sigreg-residual). r = sphere(h_{t+1}) - f_t, with
f_t the forecast of h_{t+1} at the horizon 1: one more pass of the query tokens with blocks of 1 patch
(model.tiled_queries horizon_1), with no gradient. The term is loss.sigreg_batch of r with the target N(0, c/K) of
--residual-variance. The tests run the torch code on the CPU."""
import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402

# The query tokens have blocks of 1 to 2 patches (the default of a window of 256 values).
TINY = ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--teacher", "none", "--width", "32", "--heads",
        "2", "--encoder-layers", "1", "--forecaster-layers", "1", "--forecast-block", "2", "--device", "cpu"]
RSPHERE = ["--sigreg-h", "0", "--sigreg-t", "1", "--sigreg-batch", "1", "--sigreg-residual", "1"]
FORECASTER = ("transformer.forecast_query", "transformer.layers.", "transformer.forecaster_norm.")


def test_unit_blocks_are_the_blocks_of_1_patch_with_no_random_draw():
    start = torch.tensor([1, 4, 9, 0])
    state = torch.get_rng_state()
    anchor, active = TB.unit_blocks(start, 9)
    assert torch.equal(torch.get_rng_state(), state)
    reference = TB.sample_blocks(start, 9, 1)
    assert torch.equal(anchor, reference[0]) and torch.equal(active, reference[1])


def test_the_blocks_of_a_series_with_no_k_are_the_blocks_of_1_patch_with_no_random_draw():
    series = M.Series(torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 0, 0]), "cpu")
    start = torch.tensor([3, 5, 2, 9])
    state = torch.get_rng_state()
    anchor, active = series.blocks(start, 9, None)
    assert torch.equal(torch.get_rng_state(), state)
    reference = series.blocks(start, 9, 1)
    assert torch.equal(anchor, reference[0]) and torch.equal(active, reference[1])


def latents(seed=0, scale=1.0, rows=64, patches=6):
    """(z [rows, patches, C, K] in float64 from N(0, scale^2) at each coordinate, pad): patch 0 has no real latent."""
    g = torch.Generator().manual_seed(seed)
    z = scale * torch.randn(rows, patches, 1, 16, generator=g, dtype=torch.float64)
    pad = torch.zeros(rows, patches, 1, dtype=torch.bool)
    pad[:, 0] = True
    return z, pad


def test_the_target_variance_scales_the_statistic():
    """Samples s z against N(0, s^2/K) give the statistic of z against N(0, 1/K), divided by s: the knots scale with
    s."""
    z, pad = latents()
    a = L.projections(z, 64)
    base = L.sigreg_batch(z, pad, a=a)
    for s in (0.5, 0.85, 2.0):
        torch.testing.assert_close(L.sigreg_batch(s * z, pad, a=a, variance=s * s), base / s, rtol=1e-10, atol=0)


def test_a_sample_of_the_target_is_nearer_to_the_target_than_to_other_variances():
    """512 latents in each of 2 patches from N(0, c), against the targets c, c / 2 and 2 c: the patches 1 and 2 of
    latents. The padded patch 0 goes out, as it adds no term (the 3 statistics stay the same, bit for bit). The term
    is the mean of the statistics of the patches, each with the count of the latents of its own patch: with 2 patches,
    a count of the latents of all the patches gives other statistics (with 1 patch, the 2 counts are equal). The
    projections come from a generator of their own: the test draws no number of the global generator. The statistic
    of the nearest other target is 7.2 times the matched one (1 patch: 7.0, 5 patches: 7.1). For the seeds 0 to 199 of
    z, this ratio is 6.2 or more: the margin comes from the 512 latents of each patch."""
    c = 0.72
    z, pad = latents(scale=c ** 0.5, rows=512, patches=3)
    z, pad = z[:, 1:], pad[:, 1:]
    with torch.random.fork_rng():
        torch.manual_seed(0)
        a = L.projections(z, 64)
    matched = L.sigreg_batch(z, pad, a=a, variance=c)
    others = [L.sigreg_batch(z, pad, a=a, variance=v) for v in (0.5 * c, 2 * c)]
    assert all(matched < other for other in others)


def tiny(flags, seed=0, window=256):
    """(args, model, x, ids): a tiny model and 3 random walks of ``window`` values, its training window."""
    args = train.parse_args(TINY + ["--window", str(window), "--batch-size", "3"] + flags)
    torch.manual_seed(seed)
    model, _ = train.build(args, torch.device("cpu"))
    x = 10.0 + torch.cumsum(torch.randn(3, window, 1, generator=torch.Generator().manual_seed(1)), dim=1)
    return args, model, x, torch.zeros(3, dtype=torch.long)


@pytest.fixture(scope="module")
def eval_pass():
    """(model, h, zero_pad): the tiny model of tiny([]) in eval mode, and the latents h of its rows (256 values). The
    flags of the losses (RSPHERE, --residual-before-sphere, --residual-variance) do not change the model: its weights
    stay the same, bit for bit. Thus the 3 tests of the forecasts in eval mode read this one pass."""
    args, model, x, ids = tiny([])
    model.eval()
    with torch.no_grad():
        xr = model.inputs(model.rev_norm(x), ids, ids, None, None, pad=model.rev_norm.pad_mask)
        zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
        _, h, _ = model(xr, zero_pad)
    return model, h, zero_pad


def test_the_horizon_1_forecast_reads_all_the_patches_before_its_patch(eval_pass):
    model, h, zero_pad = eval_pass
    with torch.no_grad():
        f, no_forecast = train.query_forecasts(model, h, zero_pad, horizon_1=True)
        rows = h.transpose(1, 2).reshape(-1, h.shape[1], h.shape[3])
        valid = TB.key_validity(train.rows_of(zero_pad))
        for t in (3, 7, h.shape[1] - 2):
            direct = model.forecast_block(rows[:, :t + 1], valid[:, :t + 1], 1)[:, 0]
            torch.testing.assert_close(f[:, t, 0], direct, rtol=1e-5, atol=1e-5)
    assert not no_forecast[:, 3:-1].any() and no_forecast[:, -1].all()


def test_the_residual_does_not_change_with_the_scale_of_h(eval_pass):
    """The forecaster reads h on the sphere: a residual of h at its own scale lets the encoder meet the target c with a
    longer h and an exact forecast (#528). r compares sphere(h) with f, thus no scale of h changes it."""
    model, h, zero_pad = eval_pass
    with torch.no_grad():
        r, r_pad = train.forecast_residual(model, h, zero_pad, zero_pad)
        r_long, r_pad_long = train.forecast_residual(model, 2.5 * h, zero_pad, zero_pad)
    torch.testing.assert_close(r_long, r, rtol=1e-5, atol=1e-5)
    assert torch.equal(r_pad_long, r_pad) and float(r[~r_pad].pow(2).sum(-1).max()) <= 4 * h.shape[-1] + 1e-3


def test_the_residual_before_the_sphere_reads_h_and_f_at_their_own_scale(eval_pass):
    """Clean (#528): r = h_{t+1} - f_t with h and f before the sphere. f before the sphere is the output of the RMSNorm
    of the forecaster, and on the sphere it gives the forecast of the residual on the sphere. Thus this r changes with
    the scale of h."""
    model, h, zero_pad = eval_pass
    with torch.no_grad():
        f_on, _ = train.query_forecasts(model, h, zero_pad, horizon_1=True)
        f_pre, _ = train.query_forecasts(model, h, zero_pad, horizon_1=True, on_sphere=False)
        r, r_pad = train.forecast_residual(model, h, zero_pad, zero_pad, before_sphere=True)
        r_long, _ = train.forecast_residual(model, 2.5 * h, zero_pad, zero_pad, before_sphere=True)
    torch.testing.assert_close(model.sphere(f_pre), f_on, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r, h[:, 1:] - f_pre[:, :-1])
    assert not torch.allclose(r_long[~r_pad], r[~r_pad], rtol=1e-3)


def test_the_residual_before_the_sphere_in_the_loss_gives_its_gradient_to_the_encoder_only():
    """Clean (#528) through train.latent_objective: the flag changes the residual term, and the term gives no gradient
    to the forecaster."""
    _, _, on_sphere, _ = step(RSPHERE + ["--residual-variance", "0.95"], grads=False)
    _, _, terms, grads = step(RSPHERE + ["--residual-before-sphere", "true", "--residual-variance", "0.95"])
    assert not torch.equal(terms["sigreg_residual"], on_sphere["sigreg_residual"])
    forecaster = [n for n in grads if n.startswith(FORECASTER)]
    encoder = [n for n in grads if n.startswith(("encoder.", "transformer.encoder_layers."))]
    assert forecaster and all(grads[n] is None or float(grads[n].abs().max()) == 0.0 for n in forecaster)
    assert any(grads[n] is not None and float(grads[n].abs().max()) > 0 for n in encoder)


def step(flags, grads=True):
    """One train.latent_objective of a tiny model on rows of 64 values (4 patches): (the generator state after it, the
    projections of each call of loss.sigreg_batch, the terms, the gradients of the parameters for the residual term
    alone). With ``grads`` False, or with no residual term, the step has no backward and no gradients ({}). At this
    size each SIGReg term is above 0 (15 to 27). The tests of a step read the calls, the generator, the change of the
    residual term and the gradients: no value of a term."""
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        fn = L.sigreg_batch

        def spy(*arguments, **keywords):
            calls.append(inspect.signature(fn).bind(*arguments, **keywords).arguments.get("a"))
            return fn(*arguments, **keywords)
        mp.setattr(L, "sigreg_batch", spy)
        args, model, x, ids = tiny(flags, window=64)
        torch.manual_seed(2)
        _, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    state = torch.get_rng_state()
    gradients = {}
    if grads and "sigreg_residual" in terms:
        terms["sigreg_residual"].backward()
        gradients = {n: p.grad for n, p in model.named_parameters()}
    return state, calls, terms, gradients


@pytest.fixture(scope="module")
def rsphere_step():
    """step(RSPHERE): the 2 tests of the term on the sphere read one step."""
    return step(RSPHERE)


def test_the_term_reads_the_projections_of_sigreg_on_h_and_draws_no_random_number(rsphere_step):
    state_off, _, terms_off = step(["--sigreg-h", "0", "--sigreg-t", "1", "--sigreg-batch", "1"])[:3]
    state_on, calls, terms_on, _ = rsphere_step
    assert "sigreg_residual" not in terms_off and "sigreg_residual" in terms_on
    assert torch.equal(state_on, state_off) and len(calls) == 2 and calls[1] is calls[0] is not None
    for name in ("l_align", "sigreg_e", "sigreg_t", "sigreg_batch"):
        assert torch.equal(terms_on[name], terms_off[name])


def test_the_residual_term_gives_its_gradient_to_the_encoder_only(rsphere_step):
    _, _, terms, grads = rsphere_step
    assert torch.isfinite(terms["sigreg_residual"]) and float(terms["sigreg_residual"]) > 0
    forecaster = [n for n in grads if n.startswith(FORECASTER)]
    encoder = [n for n in grads if n.startswith(("encoder.", "transformer.encoder_layers."))]
    assert forecaster and all(grads[n] is None or float(grads[n].abs().max()) == 0.0 for n in forecaster)
    assert any(grads[n] is not None and float(grads[n].abs().max()) > 0 for n in encoder)


@pytest.mark.parametrize("flags", [["--sigreg-residual", "1"], ["--query-tokens", "--residual-variance", "0"],
                                   ["--query-tokens", "--sigreg-residual", "1", "--latent-sphere", "false"],
                                   ["--query-tokens", "--residual-before-sphere", "true", "--residual-variance",
                                    "0.95"],
                                   ["--query-tokens", "--sigreg-residual", "1", "--residual-before-sphere", "true"]])
def test_the_flags_refuse_no_query_tokens_a_variance_of_0_and_no_sphere(flags):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--rep-weight", "0", "--device", "cpu"] + flags)
