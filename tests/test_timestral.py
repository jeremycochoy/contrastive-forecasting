"""The Timestral backbone (--arch timestral) end to end: the training, the head and the B4 score, with the default
blocks, with the query tokens, and with each flag that turns one of our blocks on again. Then the proofs for the query
tokens: the pooled losses are the mean over the query tokens, no forecast reads a later value, a pass of the B4 score
gives the query tokens of the training for the same block, and the head reads each query token in the frame of the end
of the context of its block.

The models are as small as the code paths permit (#534): a width of 8 with 1 head, 1 layer in each stack (2 where a
test reads the second layer, 2 + 2 where block 4 has the variate attention), a window of 256 values (16 patches, forecast
blocks of 2 patches) and 1 training step. 1 real row, 1 composite row and 1 crossfade row give the targets of a step.
The cases with patches of 32 values, the GRU and the EWMA norm train 2 steps, as before #534: the loss of step 2 reads
the student after its first AdamW update and the EMA teacher after its first update. The other teacher updates and
second AdamW updates have their checks in test_numbers.py and test_ema.py. A run with the same flags runs one time
(trained), the pooled objectives read one build (pooled_model), and the tests of the decode read the same 2 forecasters
(small_forecasters)."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
WINDOW = 256   # 16 patches of 16 values (8 of 32 values), forecast blocks of 2 patches (1 of 32 values)
# 1 real row, 1 composite row and 1 crossfade row: the yearly rows of the corpus have no target, a synthetic row has one.
TINY = ["--arch", "timestral", "--width", "8", "--heads", "1", "--encoder-layers", "1", "--forecaster-layers", "1",
        "--window", str(WINDOW), "--steps", "1", "--batch-size", "3", "--composite-ratio", "0.25", "--crossfade-ratio",
        "0.25", "--warmup", "1", "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "",
        "--run-name", "t"] + CORPUS
HEAD = ["--head", "resblock", "--steps", "1", "--batch-size", "2", "--device", "cpu", "--run-name", "h"] + CORPUS
# Each case turns on flags of the Timestral backbone. "4 blocks" has the variate attention of block 4. The flags of our
# layer run together in "our layer", and each one alone in test_timestral_blocks.py.
OUR_LAYER = ["--qk-norm", "true", "--attn-out-norm", "true", "--block-norm", "layer", "--ffn", "gelu", "--dropout", "0.1"]
CASES = {"default": [], "query tokens": ["--query-tokens"], "contrastive": ["--loss", "contrastive", "--query-tokens"],
         "4 blocks": ["--encoder-layers", "2", "--forecaster-layers", "2", "--query-tokens", "--dropout", "0.1"],
         "norm ewma": ["--norm", "ewma"], "gru": ["--patch-embedding", "gru"],
         "time scale": ["--time-scale-embedding", "learned"],
         "no sphere": ["--latent-sphere", "false", "--query-tokens"], "our layer": OUR_LAYER,
         "dropkey": ["--dropkey", "0.7"], "mup": ["--mup", "true", "--query-tokens"],
         "completep": ["--completep", "true", "--query-tokens"],
         "patch 32": ["--patch", "32"], "patch 32 query tokens": ["--patch", "32", "--query-tokens"]}
# The seed of each case: 40 + its index, or 14 more when a horizon of the step has no target (a mixup with a yearly
# row). Thus each horizon of each case has targets, and the 18 composite rows of the steps have each kind of part of a
# composite row (data.composite_row).
SEEDS = {case: str(40 + k + 14 * (case == "patch 32")) for k, case in enumerate(CASES)}
TWO_STEPS = ("norm ewma", "gru", "patch 32", "patch 32 query tokens")   # the cases with a second step (the docstring)
# 3 patches of 16 values or 2 of 32 values: 2 passes of query tokens (2 + 1, or 1 + 1), or 3 or 2 passes of our
# forecaster, and more latents than the window holds. 48 is no multiple of 32: the last patch has a part only.
HORIZON = 48
SHUFFLE = 8     # the draws of the shuffle buffer of the stream (data.SHUFFLE_WINDOWS)
# The groups of the tests (the group mark of tests/conftest.py): the groups run in parallel workers. The contrastive
# case and the 3 runs of test_the_parts_of_the_losses_csv_add_up_to_l_joint are in one group: they share a run.
GROUPS = {"default": "cases 1", "query tokens": "cases 1", "4 blocks": "cases 1", "norm ewma": "cases 1",
          "gru": "cases 1", "time scale": "cases 1", "no sphere": "cases 2", "our layer": "cases 2",
          "dropkey": "cases 2", "mup": "cases 2", "completep": "cases 2", "patch 32": "cases 2",
          "patch 32 query tokens": "cases 2", "contrastive": "cases 2"}
LOSSES_CSV, PROOFS = pytest.mark.group("cases 2"), pytest.mark.group("cases 1")


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def contexts(n=2, seed=0, window=1024, blank=0.0):
    """[n, window, 1] contexts in the layout of score.context: the first one has 300 values of left padding (75 of a
    window of 256 values: the first real patch is patch 4). blank: the value of the padding, 0 for the rules before
    #518 (the default of a model that a test builds), NaN for the rules of Timestral (a model of train.py)."""
    g = torch.Generator().manual_seed(seed)
    x = 10.0 + torch.cumsum(torch.randn(n, window, 1, generator=g), dim=1)
    x[0, :min(300, window * 75 // 256)] = blank
    return x


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """trained(flags): the folder of a training of TINY with ``flags``. A group of tests makes each run one time, and
    its tests read the folder."""
    folders = {}

    def folder(flags):
        key = tuple(flags)
        if key not in folders:
            path = tmp_path_factory.mktemp("run")
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
                torch.set_num_threads(1)
                train.main(TINY + list(flags) + ["--save-dir", str(path)])
            folders[key] = path
        return folders[key]
    return folder


@pytest.mark.parametrize("case", [pytest.param(case, marks=pytest.mark.group(GROUPS[case])) for case in CASES])
def test_train_head_score(case, trained, monkeypatch):
    """The contrastive case reads the run of test_the_parts_of_the_losses_csv_add_up_to_l_joint (the same flags). The
    head step writes its files in the folder of the run."""
    steps = 2 if case in TWO_STEPS else 1
    folder = trained(CASES[case] + ["--seed", SEEDS[case]] + ["--steps", "2"] * (steps == 2))
    losses = rows(folder / "t_losses.csv")
    assert len(losses) == steps and all(math.isfinite(float(r["loss"])) for r in losses)
    for term in (k for k in losses[0] if k.startswith(("l_align", "l_joint"))):   # each horizon has targets
        assert any(float(r[term]) for r in losses)
    backbone_path = str(folder / "t_final.pth")
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    train_head.main(["--backbone", backbone_path, "--save-dir", str(folder)] + HEAD)
    head_losses = rows(folder / "h_losses.csv")   # a step with a loss that is not finite writes no row
    assert len(head_losses) == 1 and all(math.isfinite(float(r["loss"])) for r in head_losses)
    backbone = M.load_backbone(backbone_path)
    assert isinstance(backbone, M.TimestralBackbone) and backbone.query_tokens == ("--query-tokens" in CASES[case])
    assert backbone.sphere_on == ("--latent-sphere" not in CASES[case])   # the default sphere, as the head reads it
    assert backbone.W == (32 if "--patch" in CASES[case] else 16) and backbone.window * backbone.W == WINDOW
    if backbone.query_tokens:   # one term: each query token at the weight 1
        assert list(head_losses[0]) == ["step", "loss", "hf_rows_consumed"]
    head = train_head.load_head(str(folder / "h_final.pth"), backbone.width)
    assert head.patch == backbone.W   # the head gives the values of the patches of its backbone
    forecaster = score.Forecaster(backbone, head, HORIZON, "H", torch.device("cpu"))
    out = forecaster.b4(contexts(window=WINDOW, blank=math.nan))
    assert out.shape == (2, len(TB.QUANTILES), HORIZON, 1) and np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()   # the quantiles do not cross


@PROOFS
def test_the_score_reads_the_9_paper_levels_of_the_timestral_quantiles():
    head = train_head.make_head("resblock", 8, TB.QUANTILES)
    backbone = M.build_backbone(arch="timestral", width=8, heads=1, encoder_layers=1, forecaster_layers=1,
                                window=WINDOW // 16, block_size=2).eval()
    forecaster = score.Forecaster(backbone, head.eval(), 32, "H", torch.device("cpu"))
    start = pd.Period("2020-01-01 00:00", freq="h")
    items = [{"target": c[:, 0].numpy(), "start": start} for c in contexts(window=WINDOW)]
    raw = forecaster.decoded(torch.stack([score.context(item, forecaster.context) for item in items]))
    for item, forecast, quantiles in zip(items, forecaster.forecasts(items), raw):
        for level in L.QUANTILES:   # the levels of GM-CRPS: exact values, no interpolation
            assert np.array_equal(forecast.quantile(level), quantiles[TB.QUANTILES.index(level), :, 0])
        assert np.array_equal(forecast.mean, quantiles[TB.QUANTILES.index(0.5), :, 0])


# ----------------------------------------------------------------------------- the query tokens

def tiny_backbone(window=1024, **flags):
    """A backbone of a window of `window` values, with forecast blocks of 12.5 % of its patches (2, 8 or 32). The 2
    forecaster layers: the last one computes the outputs of the query tokens only. Block 4 has the variate attention."""
    torch.manual_seed(0)
    config = dict(arch="timestral", width=8, heads=1, encoder_layers=2, forecaster_layers=2, dtype="fp32",
                  query_tokens=True, block_size=window // 128, window=window // 16)
    return M.build_backbone(**{**config, **flags}).eval()


def latents(model, x):
    """(h [N, T, H], valid [N, T]) of the contexts x [N, T * 16, 1]. The padding is on the left, thus valid marks the
    real patches."""
    x_norm = model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    ids = [torch.zeros(len(x), dtype=torch.long)] * 2
    h, _ = model.encode(model.inputs(x_norm, *ids, pad=model.rev_norm.pad_mask), pad)
    return h[:, :, 0], TB.key_validity(pad[:, :, 0])


POOLED = ["--arch", "timestral", "--query-tokens", "--width", "8", "--heads", "1", "--encoder-layers", "1",
          "--forecaster-layers", "1", "--window", str(WINDOW), "--device", "cpu"]


@pytest.fixture(scope="module")
def pooled_model():
    """(the model of pooled_objective, the state of the generator after its build). train.build reads no flag of a
    loss: the losses and the flags of the tests give the same weights and the same state of the generator. A step of
    the latent loss changes no weight and no buffer. Thus one build serves each objective, and each objective starts
    from this state, as after a build of its own."""
    torch.manual_seed(0)
    model, _ = train.build(train.parse_args(POOLED), torch.device("cpu"))
    return model, torch.get_rng_state()


def pooled_objective(loss, monkeypatch, pooled_model, *flags, tokens=True):
    """(total, terms, h, h^T, q, active) of one step of the latent loss with the query tokens, on one row with left
    padding: the negatives of the other rows and of the other channels are empty. q [T, H]: the query tokens of the
    forecast blocks of the step. ``tokens`` False: (total, terms) only, with no pass for h, h^T and q."""
    args = train.parse_args(POOLED + ["--loss", loss, *flags])
    model, state = pooled_model
    torch.set_rng_state(state)
    blocks, sample = [], TB.sample_blocks
    monkeypatch.setattr(TB, "sample_blocks", lambda *a, **k: blocks.append(sample(*a, **k)) or blocks[-1])
    x, ids = contexts(1, window=WINDOW, blank=math.nan), torch.zeros(1, dtype=torch.long)
    total, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    if not tokens:
        return total, terms
    with torch.no_grad():
        pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
        xr = model.inputs(model.rev_norm(x), ids, ids, pad=model.rev_norm.pad_mask)
        h, teacher = model.encode(xr, pad)[0][0, :, 0], model.teacher(xr, pad)[0, :, 0]
        (anchor, active), = blocks
        q = model.queries(h[None], TB.key_validity(pad[:, :, 0]), anchor, active)[0]
    return total, terms, h, teacher, q, active[0]


@PROOFS
@pytest.mark.parametrize("loss, tau, pair, fneg", [("align", None, None, None), ("contrastive", None, None, None),
                                                   ("contrastive", 2.5, None, None),
                                                   ("contrastive", 2.5, "false", None),
                                                   ("contrastive", 2.5, None, "matched")])
def test_the_pooled_loss_is_the_mean_over_the_query_tokens(loss, tau, pair, fneg, monkeypatch, pooled_model):
    # The query token of patch p forecasts the teacher latent of patch p. Its terms: L_align, or the fraction of the
    # joint loss with the representation pair of patch p - 1 (not with --representation-pair false), the other times
    # of the series of h_{p-1} (the h side), and the next query token (the f side). With --forecast-negatives matched,
    # the f side is the other times of the series of h_p. One row: the negatives of the anchor are all the negatives
    # of its time.
    flags = (("--tau", str(tau)) if tau else ()) + (("--representation-pair", pair) if pair else ())
    flags += ("--forecast-negatives", fneg) if fneg else ()
    total, terms, h, teacher, q, active = pooled_objective(loss, monkeypatch, pooled_model, *flags)
    cos, tau = lambda a, b: F.cosine_similarity(a, b, dim=-1), tau or 0.3
    tokens = active.nonzero().view(-1).tolist()   # each patch after the first real patch 4, here 5 to 15
    assert tokens == list(range(5, 16))
    if loss == "align":
        expected = torch.stack([2 - 2 * cos(q[p], teacher[p]) for p in tokens]).mean()
        assert set(terms) == {"l_rep", "l_align", "sigreg_e", "sigreg_h"}
        torch.testing.assert_close(terms["l_align"], expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(total, 40 * terms["l_align"] + 0.1 * terms["l_rep"] + terms["sigreg_e"]
                                   + terms["sigreg_h"])
        return
    P = 1 if pair == "false" else 2
    fractions, cosines, gaps, floors, above, counts, split = [], [], [], [], [], [], []
    for p in tokens:
        pairs = torch.stack([cos(q[p], teacher[p]), cos(h[p - 1], teacher[p - 1])])
        pos = pairs[:P] / tau
        negs_h = [cos(h[p - 1], teacher[t]) / tau for t in range(4, 16) if t != p - 1]
        if fneg == "matched":
            negs_f = [cos(q[p], teacher[t]) / tau for t in range(4, 16) if t != p]
        else:
            negs_f = [cos(q[p + 1], q[p]) / tau] if p + 1 < 16 else []
        negs = torch.stack(negs_f + negs_h)
        log_denom = torch.logsumexp(torch.cat([pos, negs]), 0)
        fractions.append(log_denom - torch.logsumexp(pos, 0))
        cosines.append(pairs)
        gaps.append(math.log(P) + 1 / tau - torch.logsumexp(pos, 0))
        floors.append(math.log1p(len(negs) * math.exp(-1 / tau) / P))
        above.append(log_denom - math.log(P * math.exp(1 / tau) + len(negs)))
        counts.append([len(negs_f), len(negs_h)])
        share_f = torch.exp(torch.logsumexp(negs[:len(negs_f)], 0) - torch.logsumexp(negs, 0))
        split.append(torch.stack([share_f, 1 - share_f]) * (log_denom - math.log(P) - 1 / tau))
    assert set(terms) == {"l_joint", "cos_forecast", "cos_latent", "gap_forecast", "gap_latent", "l_floor",
                          "gap_negatives", "k_f", "k_h", "negatives_f", "negatives_h", "sigreg_e", "sigreg_h"}
    k_f, k_h = torch.tensor(counts, dtype=torch.float32).mean(0)
    assert (float(terms["k_f"]), float(terms["k_h"])) == (float(k_f), float(k_h))
    if fneg == "matched":   # one row with no padding after the first real patch: as many negatives on each side
        assert terms["k_f"] == terms["k_h"] == 11
    negatives_f, negatives_h = torch.stack(split).mean(0)
    torch.testing.assert_close(terms["negatives_f"], negatives_f, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["negatives_h"], negatives_h, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["l_joint"], torch.stack(fractions).mean(), rtol=1e-5, atol=1e-6)
    cos_forecast, cos_latent = torch.stack(cosines).mean(0)
    torch.testing.assert_close(terms["cos_forecast"], cos_forecast, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["cos_latent"], cos_latent, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["gap_forecast"] + terms["gap_latent"], torch.stack(gaps).mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["l_floor"], torch.tensor(floors).mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(terms["gap_negatives"], torch.stack(above).mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(total, 4 * terms["l_joint"] + terms["sigreg_e"] + terms["sigreg_h"])


@PROOFS
@pytest.mark.parametrize("query_tokens, window", [(False, 1024), (True, 1024), (True, 4096)])
@torch.no_grad()
def test_no_forecast_reads_a_later_value(query_tokens, window):
    model = tiny_backbone(window, query_tokens=query_tokens)
    x = contexts(window=window)
    y = x.clone()
    p = window // 16 * 5 // 8   # patch 40 of 64, or 160 of 256
    y[:, p * 16:] += torch.randn(2, window - p * 16, 1)   # new values from patch p on
    h_x, valid = latents(model, x)
    h_y, _ = latents(model, y)
    torch.testing.assert_close(h_y[:, :p], h_x[:, :p])
    if query_tokens:
        # A query token reads only the patches before its block: the tokens of each block that starts at patch p or
        # before do not change. The tokens of the later blocks read the new values. The seed 1 draws a block across
        # p: it starts at p or before and ends after p. Its tokens after p must not read patch p.
        torch.manual_seed(1)
        q_x, anchor, active = model.tiled_queries(h_x, ~valid)
        torch.manual_seed(1)
        q_y, _, _ = model.tiled_queries(h_y, ~valid)
        assert bool((anchor[active] <= p).any()) and bool((anchor[active] > p).any())
        assert bool((active & (anchor <= p) & (torch.arange(anchor.shape[1]) > p)).any())   # a block across p
        torch.testing.assert_close(q_y[anchor <= p], q_x[anchor <= p])
        assert not torch.allclose(q_y[anchor > p], q_x[anchor > p])
    else:
        torch.testing.assert_close(model.forecaster(h_y, valid)[:, :p], model.forecaster(h_x, valid)[:, :p])


@PROOFS
@pytest.mark.parametrize("window", [1024, 4096])
@torch.no_grad()
def test_a_score_pass_gives_the_query_tokens_of_the_training_for_the_same_block(window):
    model = tiny_backbone(window)
    T, K = window // 16, window // 128   # 64 patches in blocks of 8, or 256 patches in blocks of 32
    h, valid = latents(model, contexts(window=window))
    # The blocks of K patches [0, K), [K, 2K), ..., [T - K, T) in a training pass.
    q = model.queries(h, valid, *TB.shifted_blocks(2, T, K, 0))
    for start in (T - 3 * K, T - K):   # a pass of B4 after the context of the block: K query tokens
        torch.testing.assert_close(model.roll_out(h[:, :start], valid[:, :start], K), q[:, start:start + K],
                                   rtol=1e-5, atol=1e-5)
    # A pass reads at most the last T - K latents (56 or 224): the distance of 2 tokens stays at most T - 1, as in
    # training.
    out = model.roll_out(h, valid, 2 * K)
    torch.testing.assert_close(out[:, :K], model.roll_out(h[:, K:], valid[:, K:], K))
    # The K query latents go back in as latents, at the mean norm of h over the real patches, for the next pass.
    norms = h.norm(dim=-1)
    scale = ((norms * valid).sum(1) / valid.sum(1)).view(-1, 1, 1)
    seq = torch.cat([h, out[:, :K] * scale / out[:, :K].norm(dim=-1, keepdim=True)], dim=1)[:, K - T:]
    seq_valid = torch.cat([valid, torch.ones_like(valid[:, :K])], dim=1)[:, K - T:]
    torch.testing.assert_close(out[:, K:], model.roll_out(seq, seq_valid, K))


@PROOFS
@torch.no_grad()
def test_a_frozen_pass_computes_the_outputs_of_the_query_tokens_only(monkeypatch):
    """In eval mode too, the last forecaster layer computes the outputs of the query tokens only: no head and no score
    reads the outputs of the context. The pass of a head step (queries) and a pass of B4 (forecast_block) agree with
    the outputs of all the tokens to the float32 rounding."""
    model = tiny_backbone(WINDOW)
    h, valid = latents(model, contexts(window=WINDOW))
    T, K = h.shape[1], model.block_size
    blocks = TB.sample_blocks(TB.first_real(~valid) + 1, T, K, torch.Generator().manual_seed(0))
    seen, forward = [], TB.TimestralLayer.forward
    monkeypatch.setattr(TB.TimestralLayer, "forward", lambda self, *a: seen.append(a[6]) or forward(self, *a))
    out = [model.queries(h, valid, *blocks), model.forecast_block(h, valid, K)]
    monkeypatch.undo()
    assert seen == [False, True] * 2

    def all_outputs(x, mask, positions, n_ctx):
        cos, sin = model.transformer.rope.tables(positions)
        for layer in model.transformer.layers:
            x = layer(x, mask, cos, sin, n_ctx, None, False)
        return model.sphere(model.transformer.forecaster_norm(x[:, n_ctx:].float()))
    reference = [all_outputs(model.with_queries(h, T), TB.dhf_mask(*blocks, valid), torch.arange(T).repeat(2), T),
                 all_outputs(model.with_queries(h, K), TB.forecast_mask(valid, K), torch.arange(T + K), T)]
    for a, b in zip(out, reference):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@PROOFS
@pytest.mark.parametrize("case", ["copies", "query tokens", "no target"])
def test_the_head_decodes_the_latents_that_the_loss_reads_only(case):
    """copy_loss: the head decodes only the latents with a target value that the loss reads, in their order. The loss
    and the gradient of the head agree with the head on all the latents (the code before) to the float32 rounding.
    The latents of a copy have more patches than its targets."""
    g = torch.Generator().manual_seed(0)
    T = 21 if case == "copies" else 20
    latents, targets = torch.randn(3, T, 8, generator=g), torch.randn(3, 20, 16, generator=g)
    keep = torch.rand(3, 20, 16, generator=g) > 0.3
    keep[:, 5:9] = False   # patches with no target value
    keep[2] = False        # a row with no target
    if case == "no target":
        keep[:] = False
    seen, out = [], []
    for code in ("before", "now"):
        torch.manual_seed(1)
        head = train_head.make_head("resblock", 8, TB.QUANTILES)
        if code == "now":
            head.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0]))
            loss = train_head.copy_loss(head, latents, targets, keep)
        else:
            loss = L.pinball(head(latents)[:, :20], targets, keep, head.levels)
        loss.backward()
        out.append((loss.detach(), torch.cat([p.grad.flatten() for p in head.parameters()])))
    read = keep.any(dim=-1)
    assert torch.equal(seen[0], latents[:, :20][read])
    torch.testing.assert_close(out[1][0], out[0][0], rtol=1e-6, atol=0)
    if case == "no target":
        assert out[1][0] == 0 and not out[1][1].any()
    else:
        assert float((out[1][1] - out[0][1]).norm() / out[0][1].norm()) < 1e-6


@PROOFS
def test_a_forecaster_with_no_layer_gives_the_query_tokens():
    """--forecaster-layers 0: in training, the forecaster gives the T query tokens, as in eval mode, and not the tokens
    of the 2 streams. Then a training step runs."""
    model = tiny_backbone(WINDOW, forecaster_layers=0)
    h, valid = latents(model, contexts(window=WINDOW))
    blocks = TB.sample_blocks(TB.first_real(~valid) + 1, h.shape[1], model.block_size, torch.Generator().manual_seed(0))
    q = [model.train(training).queries(h, valid, *blocks) for training in (False, True)]
    assert q[1].shape == h.shape and torch.equal(q[1], q[0])
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--width", "8", "--heads", "1",
                             "--encoder-layers", "1", "--forecaster-layers", "0", "--window", str(WINDOW),
                             "--device", "cpu"])
    step_model, _ = train.build(args, torch.device("cpu"))
    ids = torch.zeros(2, dtype=torch.long)
    total, _, _ = train.latent_objective(step_model.train(), contexts(window=WINDOW, blank=math.nan), ids, ids, None,
                                         None, args)
    assert math.isfinite(total.item())


@PROOFS
def test_the_attention_head_refuses_the_query_tokens(tmp_path):
    torch.save(tiny_backbone(WINDOW).state_dict(), tmp_path / "q.pth")
    with pytest.raises(SystemExit, match="--head attention"):
        train_head.main(["--backbone", str(tmp_path / "q.pth"), "--save-dir", str(tmp_path)] + HEAD
                        + ["--head", "attention"])


@PROOFS
def test_the_head_targets_of_the_timestral_input_block():
    norm, x = M.CausalNorm(16), contexts()
    norm(x)
    # Without the query tokens, a target of copy j at patch t: the values of patch t + 1 + j in the frame of the
    # statistics at the end of patch t, with the asinh. The B4 score inverts this frame at the end of the context.
    targets = train_head.copy_targets(norm, x, 2)
    t, j = 30, 2
    loc, scale = norm.mean[1, t * 16 + 15, 0], norm.stdev[1, t * 16 + 15, 0]
    expected = torch.asinh((x[1, (t + 1 + j) * 16:(t + 2 + j) * 16, 0] - loc) / scale)
    values, keep = targets[j]
    torch.testing.assert_close(values[1, t], expected)
    assert bool(keep[1, t].all()) and not bool(keep[0, 16].any())   # patch 17 of row 0 is in the left padding
    # With the query tokens, the target of the query token of patch p: the values of patch p in the frame of the
    # statistics at the end of the patch before its block, the end of the context of the B4 pass.
    anchor, active = TB.shifted_blocks(2, 64, 8, 2)   # the blocks [2, 10), [10, 18), ..., [42, 50), ..., [58, 64)
    active[:, :5] = False
    values, keep = train_head.query_targets(norm, x, None, None, anchor, active)
    loc, scale = norm.mean[1, 41 * 16 + 15, 0], norm.stdev[1, 41 * 16 + 15, 0]
    torch.testing.assert_close(values[1, 45], torch.asinh((x[1, 45 * 16:46 * 16, 0] - loc) / scale))
    assert bool(keep[1, 45].all()) and bool(keep[1, 5].all())
    assert not bool(keep[1, 4].any()) and not bool(keep[0, 17].any())   # no query token, and the left padding


@PROOFS
def test_the_contrastive_weight_sets_the_weight_of_the_pooled_contrastive_term(monkeypatch, pooled_model):
    # 1 x contrastive + 0.025 x SIGReg on e + 0.25 x SIGReg on h is the loss of 4, 0.1 and 1, divided by 4.
    old_total, old_terms = pooled_objective("contrastive", monkeypatch, pooled_model, "--sigreg-e", "0.1", tokens=False)
    total, terms = pooled_objective("contrastive", monkeypatch, pooled_model, "--contrastive-weight", "1",
                                    "--sigreg-e", "0.025", "--sigreg-h", "0.25", tokens=False)
    for name in ("l_joint", "sigreg_e", "sigreg_h"):
        torch.testing.assert_close(terms[name], old_terms[name])
    torch.testing.assert_close(total, terms["l_joint"] + 0.025 * terms["sigreg_e"] + 0.25 * terms["sigreg_h"])
    torch.testing.assert_close(4 * total, old_total)


@PROOFS
@pytest.mark.parametrize("flags", [["--loss", "align", "--query-tokens"], ["--loss", "contrastive"],
                                   ["--loss", "values", "--query-tokens"]])
def test_the_contrastive_weight_needs_the_pooled_contrastive_term(flags, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--contrastive-weight", "1", *flags])
    assert "--contrastive-weight needs --loss contrastive and --query-tokens" in capsys.readouterr().err


@PROOFS
def test_the_2_gaps_split_the_gap_of_the_numerator_along_the_straight_path():
    # gap_forecast + gap_latent = log(2 e^(1/tau)) - log(e^(s_f/tau) + e^(s_r/tau)), and each gap is the integral of
    # the share of its pair in the numerator along the straight path from (s_f, s_r) to (1, 1). An anchor with no
    # forecast has the representation pair only: its gap is (1 - s_r) / tau, all in gap_latent (#518).
    g, tau = torch.Generator().manual_seed(0), 0.3
    f, h, teacher = (torch.randn(3, 9, 2, 8, generator=g, dtype=torch.float64) for _ in range(3))
    f[0, 2], h[0, 2] = teacher[0, 3], teacher[0, 2]     # s_f = s_r = 1: both gaps are 0
    teacher[0, 5], h[0, 5] = teacher[0, 6], f[0, 5]     # s_f = s_r < 1: the share is 1/2
    pad, no_forecast = torch.zeros(3, 9, 2, dtype=torch.bool), torch.zeros(3, 9, 2, dtype=torch.bool)
    pad[1, :3], no_forecast[2, 5] = True, True          # the left padding, a patch with no query token
    parts = L.positive_parts(f, h, teacher, pad, tau, no_forecast)
    n = lambda x: F.normalize(x, dim=-1)
    s_f, s_r = (n(teacher)[:, 1:] * n(f)[:, :-1]).sum(-1), (n(h)[:, :-1] * n(teacher)[:, :-1]).sum(-1)
    keep_h = ~(pad[:, :-1] | pad[:, 1:])                # the anchors h_t: the mean of the 2 gaps
    keep_f = keep_h & ~no_forecast[:, :-1]              # the anchors f_t
    t = (torch.arange(4000, dtype=torch.float64) + 0.5) / 4000
    on_path = lambda s: s.unsqueeze(-1) + t * (1 - s.unsqueeze(-1))
    share = torch.sigmoid((on_path(s_f) - on_path(s_r)) / tau).mean(-1) * keep_f
    expected = {"cos_forecast": s_f[keep_f], "cos_latent": s_r[keep_h],
                "gap_forecast": ((1 - s_f) / tau * share)[keep_h],
                "gap_latent": ((1 - s_r) / tau * (1 - share))[keep_h]}
    for name, v in expected.items():
        torch.testing.assert_close(parts[name], v.mean().float(), rtol=1e-5, atol=1e-6)
    whole = torch.where(keep_f, math.log(2) + 1 / tau - torch.logaddexp(s_f / tau, s_r / tau), (1 - s_r) / tau)
    torch.testing.assert_close(parts["gap_forecast"] + parts["gap_latent"], whole[keep_h].mean().float(),
                               rtol=1e-5, atol=1e-6)


@PROOFS
def test_tau_sets_the_temperature_of_the_contrastive_fraction_and_of_l_rep(capsys):
    base = ["--arch", "timestral", "--query-tokens"]
    assert train.parse_args(base + ["--loss", "contrastive"]).tau == 0.3
    assert train.parse_args(base + ["--loss", "align"]).tau == 1.0
    assert train.parse_args(base + ["--loss", "contrastive", "--tau", "2.5"]).tau == 2.5
    for flags, message in ((base + ["--loss", "contrastive", "--tau", "0"], "--tau is above 0"),
                           (["--loss", "values", "--tau", "1"], "--loss values reads no --tau")):
        with pytest.raises(SystemExit):
            train.parse_args(flags)
        assert message in capsys.readouterr().err


@PROOFS
def test_the_representation_pair_needs_the_contrastive_loss(capsys):
    base = ["--arch", "timestral", "--query-tokens"]
    assert train.parse_args(base + ["--loss", "contrastive"]).representation_pair == "true"
    for flags in (base, []):   # the query tokens and our forecaster
        args = train.parse_args(flags + ["--loss", "contrastive", "--representation-pair", "false"])
        assert args.representation_pair == "false"
    for loss in ("align", "values"):   # L_rep has no other positive pair. The value loss has no pair.
        with pytest.raises(SystemExit):
            train.parse_args(["--loss", loss, "--representation-pair", "false"])
        assert "--representation-pair needs --loss contrastive" in capsys.readouterr().err


@LOSSES_CSV
@pytest.mark.parametrize("flags", [[], ["--representation-pair", "false", "--ema-tau", "0"],
                                   ["--forecast-negatives", "matched"]])
def test_the_parts_of_the_losses_csv_add_up_to_l_joint(flags, trained):
    # At each step, l_joint = l_floor + gap_forecast + gap_latent + gap_negatives, and negatives_f + negatives_h =
    # l_floor + gap_negatives, to the fp32 rounding. With no representation pair, gap_latent is 0, and cos_latent stays.
    # With --ema-tau 0, the teacher copies the student after each step: at step 2, the representation pair is the
    # trivial pair, at cosine 1. Thus this run has 2 steps. The run of no flag is the run of the contrastive case of
    # test_train_head_score.
    steps = ["--steps", "2"] if "--ema-tau" in flags else []
    losses = rows(trained(["--loss", "contrastive", "--query-tokens"] + flags + steps + ["--seed", SEEDS["contrastive"]])
                  / "t_losses.csv")
    assert len(losses) == (2 if steps else 1)
    for r in losses:
        parts = [float(r[k]) for k in ("l_floor", "gap_forecast", "gap_latent", "gap_negatives")]
        assert math.isclose(sum(parts), float(r["l_joint"]), rel_tol=1e-6, abs_tol=1e-6)
        sides = float(r["negatives_f"]) + float(r["negatives_h"])
        assert math.isclose(sides, parts[0] + parts[3], rel_tol=1e-6, abs_tol=1e-6)
        if "--ema-tau" in flags:
            assert parts[2] == 0.0 and abs(float(r["cos_latent"]) - 1) < 1e-5


@PROOFS
def test_patch_32_needs_the_timestral_arch(capsys):
    with pytest.raises(SystemExit):
        train.main(["--patch", "32", "--device", "cpu", "--steps", "1"] + CORPUS)
    assert "--patch 32 needs --arch timestral" in capsys.readouterr().err


@PROOFS
def test_a_window_must_hold_whole_patches_of_32_values(capsys):
    with pytest.raises(SystemExit):
        train.main(TINY + ["--patch", "32", "--window", "1040"])
    assert "a multiple of 32 values" in capsys.readouterr().err


# ----------------------------------------------------------------------------- the decode of Timestral

@pytest.fixture(scope="module")
def small_forecasters():
    """The Forecasters (horizon 96) of the decode of Timestral and of the decode before #518 ("ours"), of one backbone
    with the query tokens and one head. The code before built each forecaster from the seed 0, thus from the same
    weights. A pass changes no weight: thus the tests of the decode read the same 2 forecasters."""
    torch.manual_seed(0)
    head = train_head.make_head("resblock", 8, TB.QUANTILES).eval()
    backbone = M.build_backbone(arch="timestral", width=8, heads=1, encoder_layers=1, forecaster_layers=1,
                                query_tokens=True, window=WINDOW // 16, block_size=2).eval()
    return [score.Forecaster(backbone, head, 96, "H", torch.device("cpu"), decode=decode)
            for decode in ("timestral", "ours")]


@PROOFS
def test_the_decode_of_timestral_gives_minus_the_forecast_of_minus_the_context(small_forecasters):
    """timestral forecaster.py, forecast: the mean of the forecasts of x and of -x. Thus the forecast of -x is minus
    the forecast of x, with the levels the other way. A context with negative values gets no floor at 0."""
    x = contexts(window=WINDOW) - 10.0
    new, old = small_forecasters
    assert np.allclose(new.decoded(-x), -new.decoded(x)[:, ::-1], atol=1e-4)
    assert not np.allclose(old.decoded(-x), -old.decoded(x)[:, ::-1], atol=1e-4)


@PROOFS
def test_the_decode_of_timestral_has_no_negative_forecast_for_a_context_of_no_negative_value(small_forecasters):
    """timestral forecaster.py, nonnegative_context: the floor 0 for a context whose values are all 0 or more. The
    values are 0.001 to 0.011: without the floor, a forecast of the decode of Timestral is below 0 (-0.006)."""
    x = 0.001 + 0.01 * contexts(window=WINDOW).abs() / contexts(window=WINDOW).abs().max()
    new, old = small_forecasters
    assert (new.decoded(x) >= 0).all() and (old.decoded(x) < 0).any()


@PROOFS
def test_the_cap_keeps_a_forecast_near_the_observed_values_of_its_context():
    """timestral forecaster.py, _cap_quantiles: [min - 1e4 s, max + 1e4 s] of the observed values of the context. A
    value that is not observed does not move the bounds."""
    x = torch.tensor([[[1.0], [float("nan")], [3.0], [1e9]]])
    missing = torch.tensor([[[False], [True], [False], [True]]])
    values = torch.tensor([-1e9, 0.0, 2.0, 1e9]).view(1, 1, 1, 4)
    out = score.cap_forecasts(values, x, missing, torch.full((1, 1, 1, 1), 1e-3))
    assert torch.allclose(out, torch.tensor([1.0 - 10.0, 0.0, 2.0, 3.0 + 10.0]).view(1, 1, 1, 4))


@PROOFS
def test_the_decode_of_timestral_reads_the_full_context_in_each_pass(small_forecasters, monkeypatch):
    """timestral forecaster.py, max_context: a pass reads the full context, 16 patches here. The decode before #518
    reads the window less the forecast block, 14 patches."""
    seen, block = [], M.TimestralBackbone.forecast_block
    monkeypatch.setattr(M.TimestralBackbone, "forecast_block",
                        lambda self, ctx, *a, **k: seen.append(ctx.shape[1]) or block(self, ctx, *a, **k))
    for forecaster in small_forecasters:   # the decode of Timestral, then the decode before #518, at the horizon 16
        score.Forecaster(forecaster.backbone, forecaster.head, 16, "H", torch.device("cpu"),
                         decode=forecaster.decode).b4(contexts(window=WINDOW))
    assert seen == [16, 14]
