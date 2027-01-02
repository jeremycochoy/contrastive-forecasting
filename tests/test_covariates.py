"""The covariates of --covariates (#513) and the constant positive of L_rep (--rep-positive constant).

With --covariates, a draw of GiftEvalPretrain is one series: its target rows and its past covariate rows
(`past_feat_dynamic_real`), cut at one start. The variate attention of the Timestral backbone reads the rows of
the same series behind the firewall of the released code: a past covariate row reads no target row. The rows of
a series share their forecast blocks. A past covariate row is no anchor of L_align, and it stays in L_rep and
SIGReg. In the contrastive loss, it is an anchor h_t and no anchor f_t (#518). The tests of timestral-reproduction
(`--covariates`) are the model of these tests. The models are small and run on the CPU.

The models have a width of 8 with 1 head (#534). Block 4 has the variate attention (timestral_blocks.VARIATE_EVERY):
the models of the rows of a series have 4 blocks or more, and the tiny models have 4 + 4 layers, thus a variate
attention in each stack. The training runs have 5 rows (3 real rows hold the largest draw of the corpus).
"""
import gzip
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

DATA = Path(__file__).resolve().parent / "data"
INDEX, CORPUS_ROOT = str(DATA / "index.json.gz"), str(DATA / "corpus")
LENGTH = 700   # the values of a row of the corpus with covariates
SHUFFLE = 64   # a small shuffle buffer: the tests need no more


def same(a, b):
    """a and b hold the same values. NaN marks a value that is not observed, and NaN is equal to NaN."""
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


# ----------------------------------------------------------------------------- a corpus with covariates

def write_source(root, name, freq, target_dim, cov_dim, rows):
    """One record batch of `rows` rows in `<root>/<name>/data.arrow`, and its entry of the index. Each value tells
    where it comes from: 100,000 * (row + 1) + 10,000 * (variate + 1) + t + 1, and the variate of a covariate is
    5. Thus each value is above 0, and a window tells its row, its variate and its last time."""
    flt = pa.list_(pa.float32())
    fields = [("target", flt if target_dim == 1 else pa.list_(flt, target_dim))]
    if cov_dim:
        fields.append(("past_feat_dynamic_real", pa.list_(flt, cov_dim)))
    schema = pa.schema(fields)
    t = np.arange(LENGTH, dtype=np.float64) + 1
    value = lambda r, v: (100_000 * (r + 1) + 10_000 * (v + 1) + t).astype(np.float32).tolist()
    target = [[value(r, v) for v in range(target_dim)] if target_dim > 1 else value(r, 0) for r in range(rows)]
    columns = [pa.array(target, type=schema.field("target").type)]
    if cov_dim:
        columns.append(pa.array([[value(r, 4)] * cov_dim for r in range(rows)], type=schema.field(1).type))
    (root / name).mkdir(parents=True)
    path = root / name / "data.arrow"
    with pa.ipc.new_stream(str(path), schema) as writer:
        writer.write_batch(pa.record_batch(columns, schema=schema))
    size = path.stat().st_size
    return {"freq": freq, "weight": 1.0, "uniform": False, "rows": rows, "target_dim": target_dim,
            "cov_dim": cov_dim, "files": [[f"{name}/data.arrow", 0]], "batches": [[0, 0, size, rows]]}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """(index path, root): 4 hourly rows with 2 target variates and 1 covariate, and 4 daily univariate rows."""
    root = tmp_path_factory.mktemp("covariates")
    index = {"revision": None, "max_dim": 128,
             "sources": {"cov_hourly": write_source(root, "cov_hourly", "H", 2, 1, 4),
                         "plain_daily": write_source(root, "plain_daily", "D", 1, 0, 4)}}
    with gzip.open(root / "index.json.gz", "wt") as f:
        json.dump(index, f)
    return str(root / "index.json.gz"), str(root)


def origin(window):
    """(row, variate, last time) of a window of the corpus with covariates."""
    last = int(window[-1])
    return last // 100_000, last // 10_000 % 10 - 1, last % 10_000


def draw_batches(corpus, n, batch_size=16, window=64, seed=0):
    index, root = corpus
    return list(itertools.islice(data.real_draw_batches(batch_size, [seed, 0], index, root, window), n))


# ----------------------------------------------------------------------------- the stream

def test_the_rows_of_a_draw_share_their_series_their_start_and_their_roles(corpus, monkeypatch):
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    seen_covariate = seen_two = False
    for x, freq, seasonality, group_ids, roles in draw_batches(corpus, 6):
        assert x.shape == (16, 64, 1) and group_ids.shape == roles.shape == freq.shape == (16,)
        for g in group_ids.unique().tolist():
            rows = (group_ids == g).nonzero().squeeze(1).tolist()
            if g < 0:            # a padding row: no observed value, a target, a series of its own
                assert len(rows) == 1 and x[rows[0]].isnan().all() and roles[rows[0]] == data.ROLE_TARGET
                continue
            where = [origin(x[r, :, 0].numpy()) for r in rows]
            assert len({(row, last) for row, _, last in where}) == 1          # one row of the corpus, one start
            assert len({(int(freq[r]), int(seasonality[r])) for r in rows}) == 1
            for r, (_, variate, _) in zip(rows, where):
                assert roles[r] == (data.ROLE_PAST_COV if variate == 4 else data.ROLE_TARGET)
            assert [variate == 4 for _, variate, _ in where] == sorted(variate == 4 for _, variate, _ in where)
            seen_covariate |= any(variate == 4 for _, variate, _ in where)
            seen_two |= sum(variate != 4 for _, variate, _ in where) == 2
    assert seen_covariate and seen_two


def test_a_step_packs_whole_draws_and_a_draw_that_does_not_fit_waits_for_the_next_step():
    groups = [[1, 2, 3], [4, 5], [6], [7, 8, 9], [10]]
    steps = list(itertools.islice(data.pack_groups(iter(groups + [[0]] * 20), 4), 3))
    assert steps[:2] == [[[1, 2, 3], [6]], [[4, 5], [10], [0]]]


def test_a_step_puts_aside_64_draws_or_less_and_each_draw_comes_out_one_time_in_order():
    def draws():
        for k in itertools.count():
            yield [k] * (3 if k % 2 else 1)
    steps = list(itertools.islice(data.pack_groups(draws(), 4), 100))
    out = [g[0] for step in steps for g in step]
    assert sorted(out) == list(range(len(out))) and all(sum(map(len, s)) <= 4 for s in steps)


def test_padding_rows_fill_the_free_rows_of_a_step():
    labels = np.array([[7, 3], [8, 2]], dtype=np.int64)
    w = lambda v: np.full(8, v, dtype=np.float32)
    x, freq, seasonality, group_ids, roles = data.collate_draws(
        [([(w(1), 0), (w(2), 1)], 1), ([(w(3), 0)], 0)], 5, 8, labels)
    assert x[:3, :, 0].tolist() == [[1] * 8, [2] * 8, [3] * 8] and x[3:].isnan().all()   # NaN: no observed value
    assert group_ids.tolist() == [0, 0, 1, -1, -2]
    assert roles.tolist() == [data.ROLE_TARGET, data.ROLE_PAST_COV, data.ROLE_TARGET, data.ROLE_TARGET,
                              data.ROLE_TARGET]
    assert freq.tolist() == [8, 8, 7, 0, 0] and seasonality.tolist() == [2, 2, 3, 0, 0]
    assert data.role_counts(group_ids, roles) == {"target": 2, "past_covariate": 1, "padding": 2}


def test_a_step_must_hold_the_largest_draw_of_the_index(corpus):
    # A draw of cov_hourly can give 3 rows: the 2 target variates and the covariate.
    with pytest.raises(ValueError, match="3 rows"):
        next(data.real_draw_batches(2, [0, 0], *corpus, window=64))


def test_the_steps_add_the_synthetic_rows_as_targets_each_a_series_of_its_own(corpus, monkeypatch):
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    index, root = corpus
    stream = data.batches(8, "timestral", 0.0, 0.25, 0.25, 0, seed=0, index=index, root=root, window=64,
                          covariates=True)
    x, freq, seasonality, group_ids, roles = next(stream)
    assert x.shape == (8, 64, 1) and roles.shape == group_ids.shape == (8,)
    assert bool((roles[4:] == data.ROLE_TARGET).all())
    assert len(set(group_ids[4:].tolist())) == 4 and not set(group_ids[4:].tolist()) & set(group_ids[:4].tolist())


def test_the_first_batch_of_the_full_index_has_about_24_percent_of_past_covariate_rows(monkeypatch):
    """The draws of the full index, with values of the dims of each family in place of the reads of the Hub: about
    24 % of the 204 GiftEvalPretrain rows of the first batch are past covariates (timestral-reproduction: 48). The
    shuffle buffer holds the 4,096 draws of the stream (data.SHUFFLE_WINDOWS): 42 past covariate rows, the batch of
    the code before #534. Over 30 seeds, one batch has a standard deviation of about 10 rows, and each size of the
    buffer gives another batch. The fault "cov_dim // 2" of data.families gives a mean of 31 to 32 rows over 20
    seeds, below the bound of 35 rows. At this seed, it gives 31 rows with 4,096 draws, and 41 rows with 256 draws:
    the test with 256 draws did not find it."""
    def fake_pools(fams, revision, root, rng, window):
        pools = []
        for family in fams:
            fields = []
            for d in family["dims"]:
                if d:
                    values = np.ones(2 * d * 2 * window, dtype=np.float32)
                    starts = np.arange(2 * d, dtype=np.int64).reshape(2, d) * 2 * window
                    fields.append((values, starts, starts + 2 * window))
            pool = data.ResidentPool([])
            pool.blocks, pool.cdf = [data.Block(fields, True)], np.ones(1)
            pools.append(pool)
        return pools
    monkeypatch.setattr(data, "open_pools", fake_pools)
    _, _, _, group_ids, roles = next(data.real_draw_batches(204, [20260520, 0], window=16))
    counts = data.role_counts(group_ids, roles)
    assert sum(counts.values()) == 204 and counts["padding"] <= 4
    assert 0.17 <= counts["past_covariate"] / 204 <= 0.31


@pytest.mark.parametrize("kwargs, digest", [
    (dict(batch_size=8, mix="timestral", arma_ratio=0.25, composite_ratio=0.25, crossfade_ratio=0.25, triplets=0),
     "58047ef928849c22"),
    (dict(batch_size=9, mix="paper", arma_ratio=0.25, composite_ratio=0.0, crossfade_ratio=0.0, triplets=1),
     "fced49c7a7865dd4"),
    (dict(batch_size=6, mix="timestral", arma_ratio=0.0, composite_ratio=0.2, crossfade_ratio=0.2, triplets=0,
          channels=2, window=256), "8312a17b88bb8566")])
def test_without_the_flag_the_batches_stay_the_same_bit_for_bit(kwargs, digest, monkeypatch):
    """The digests of 3 batches of the code before --covariates (commit baf99a03)."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    h = hashlib.sha256()
    for batch in itertools.islice(data.batches(seed=2, index=INDEX, root=CORPUS_ROOT, **kwargs), 3):
        assert len(batch) == 3
        for t in batch:
            h.update(t.numpy().tobytes())
    assert h.hexdigest()[:16] == digest


# ----------------------------------------------------------------------------- the masks and the leak

def series_of(group_ids, roles):
    return M.Series(torch.tensor(group_ids), torch.tensor(roles), "cpu")


def test_a_past_covariate_row_reads_no_target_row():
    # Rows: series 0 (a target, 2 past covariates), series 1 (a target). Row 2 starts at patch 2.
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    valid = torch.ones(4, 3, dtype=torch.bool)
    valid[2, :2] = False
    mask = TB.variate_mask(torch.tensor([0, 0, 0, 1]), torch.tensor([t, c, c, t]), valid, n_query=3)
    assert mask.shape == (6, 4, 4) and mask.is_contiguous()   # the fused attention kernels refuse other strides
    assert not mask[:, 1:3, 0].any()                      # a covariate reads no target
    assert mask[:, 0, 1].all() and mask[:, 1, 2].any()     # a target reads its covariates, and so does a covariate
    assert not mask[:, :3, 3].any() and not mask[:, 3, :3].any()          # no row of another series
    assert mask[:, range(4), range(4)].all()                              # the diagonal is always open
    assert mask[:2, 0, 2].tolist() == [False, False] and mask[2:, 0, 2].all()   # a context key must be valid


def tiny_backbone(**kwargs):
    torch.manual_seed(0)
    config = dict(width=8, heads=2, encoder_layers=4, forecaster_layers=4, query_tokens=True, block_size=4,
                  window=8, dtype="fp32")
    model = M.TimestralBackbone(**{**config, **kwargs})
    model.make_teacher()
    return model.eval()


@pytest.fixture(scope="module")
def tiny_models():
    """{the arguments of tiny_backbone: (the model, the state of the generator after its build)}: one build for each
    set of arguments in a worker."""
    return {}


@pytest.fixture
def tiny(tiny_models):
    """tiny(**kwargs) gives tiny_backbone(**kwargs) of tiny_models, and sets the generator to its state after the
    build: thus a test draws the rows of the code before, which built the model in the test. At the end of the test,
    the model is in eval mode again, with no gradient: a test does not change the model of the next test."""
    used = []

    def get(**kwargs):
        key = tuple(sorted(kwargs.items()))
        if key not in tiny_models:
            tiny_models[key] = (tiny_backbone(**kwargs), torch.get_rng_state())
        model, state = tiny_models[key]
        torch.set_rng_state(state)
        used.append(model)
        return model
    yield get
    for model in used:
        model.eval()
        model.zero_grad(set_to_none=True)


def latents(model, x, series):
    """(h [N, T, H], the padding [N, T]) of the student, with x [N, T_raw, 1] (rows of one channel)."""
    x_norm = model.rev_norm(x)
    zero_pad = M.patch_padding(model.rev_norm.pad_mask, model.W)
    xr = model.inputs(x_norm, None, None, pad=model.rev_norm.pad_mask)
    h, _ = model.encode(xr, zero_pad, series=series)
    return h[:, :, 0], zero_pad[:, :, 0]


def test_the_rows_of_a_series_share_their_forecast_blocks(tiny):
    """The rows of a series share their blocks. A query token is active only when it reads a valid key of its row
    before its block. Thus a row that starts after its series has no active query token in a block that starts at
    or before its first real patch."""
    model = tiny()
    x = torch.randn(5, 128, 1)
    x[1, :40] = 0.0                                       # row 1 starts at patch 2: its series starts at patch 0
    series = series_of([3, 3, -1, 7, 7], [0, 1, 0, 0, 1])
    h, pad = latents(model, x, series)
    _, anchor, active = model.tiled_queries(h, pad, series=series)
    assert torch.equal(anchor[0], anchor[1]) and torch.equal(anchor[3], anchor[4]) and torch.equal(active[3], active[4])
    assert active[0].tolist() == [False] + [True] * 7    # the blocks of the series start after its first patch
    assert active[1].tolist() == (anchor[1] > 2).tolist()


def test_a_row_of_zeros_only_does_not_move_the_start_of_its_series(tiny, monkeypatch):
    """The released group_first_observed_patch ignores a row with no observed value. Thus the blocks of a series with
    a target row that starts at patch 5 and a covariate row of zeros only start after patch 5, as the blocks of the
    same target alone. This applies in a training step (latent_objective) and in tiled_queries alone."""
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    model = tiny().train()
    x = torch.randn(3, 128, 1).cumsum(1) + 10.0
    x[0, :80] = 0.0                                       # the target starts at patch 5
    x[1] = 0.0                                            # its covariate: zeros only
    x[2] = x[0]                                           # the same target, alone in its series
    series = series_of([0, 0, 1], [t, c, t])
    after_patch_5 = [False] * 6 + [True] * 2
    blocks, sample = [], TB.sample_blocks
    monkeypatch.setattr(TB, "sample_blocks", lambda *a, **k: blocks.append(sample(*a, **k)) or blocks[-1])
    ids = torch.zeros(3, dtype=torch.long)
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--covariates"])
    train.latent_objective(model, x, ids, ids, None, None, args, series)
    (_, active), = blocks                                 # one row for each series
    assert active.tolist() == [after_patch_5] * 2
    h, pad = latents(model, x, series)
    no_token = [False] * 8                                # the row of zeros reads no real key
    assert model.tiled_queries(h, pad, series=series)[2].tolist() == [after_patch_5, no_token, after_patch_5]


def test_the_query_tokens_of_a_row_that_starts_after_its_series_are_finite(tiny):
    """The blocks of a series start after the first real patch of its first row. Thus a row that starts after it has
    query tokens with no valid key of its row before their block: they are not active. The outputs and the gradients
    of all the query tokens are finite."""
    model = tiny()
    x = torch.randn(3, 128, 1).cumsum(1) + 10.0
    x[1, :48] = 0.0                                       # a target that starts at patch 3
    x[2, :80] = 0.0                                       # a covariate that starts at patch 5
    series = series_of([0, 0, 0], [data.ROLE_TARGET, data.ROLE_TARGET, data.ROLE_PAST_COV])
    h, pad = latents(model, x, series)
    q, anchor, active = model.tiled_queries(h, pad, series=series)
    assert active[0, 1:].all() and pad[1, :3].all() and pad[2, :5].all()
    assert active[1].tolist() == (anchor[1] > 3).tolist() and active[2].tolist() == (anchor[2] > 5).tolist()
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(q.sum(), params, allow_unused=True)
    assert bool(q.isfinite().all()) and all(g is None or bool(g.isfinite().all()) for g in grads)


def test_a_query_token_that_reads_no_real_key_is_no_key_of_the_variate_attention():
    """At a query token, the variate attention reads a row only when the query token of that row reads a valid key of
    its row before its block. At a context token, it reads only a valid key (timestral masks.py,
    build_two_stream_variate_mask). The diagonal stays open."""
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    valid = torch.tensor([[True] * 4, [False, False, True, True]])      # the covariate starts at patch 2
    anchor = torch.tensor([[0, 1, 1, 3]] * 2)
    active = torch.tensor([[False, True, True, True]] * 2)
    reading = TB.reading_queries(anchor, active, valid)
    assert reading.tolist() == [[False, True, True, True], [False, False, False, True]]
    mask = TB.variate_mask(torch.tensor([0, 0]), torch.tensor([t, c]), valid, 4, reading)
    assert mask[4:, 0, 1].tolist() == [False, False, False, True]      # the target reads its covariate at patch 3
    assert mask[4:, 0, 0].all() and mask[4:, 1, 1].all()               # the diagonal
    assert mask[:4, 0, 1].tolist() == [False, False, True, True]       # the context tokens: the valid keys


# The flags of the gradient-bound test: those of the run timestral_w4096_align_cov_rep1c, on a small model. Its 6 + 2
# layers have the variate attention in block 4 (layer 3 of the encoder and of its EMA teacher) and in block 8 (layer 1
# of the forecaster), as the 4 + 4 layers before #534, and each forecaster layer has 2 RMSNorms.
BOUNDED = ["--arch", "timestral", "--query-tokens", "--covariates", "--rep-weight", "1", "--rep-positive", "constant",
           "--window", "128", "--forecast-block", "4", "--width", "8", "--heads", "1", "--encoder-layers", "6",
           "--forecaster-layers", "2", "--device", "cpu", "--compile", "false"]


def bounded_run(args):
    """(model, AdamW, the rows with no late start, series, ids) of the gradient-bound test, as train.build makes them
    at the seed 0."""
    torch.manual_seed(0)
    model, opt = train.build(args, torch.device("cpu"))
    full = torch.randn(4, 128, 1).cumsum(1) + 10.0
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    return model, opt, full, series_of([0, 0, 1, 1], [t, c, t, c]), torch.zeros(4, dtype=torch.long)


def largest_gradient(model, opt, rows, ids, args, series):
    """The largest gradient of forecast_query in one train.latent_objective on the rows."""
    opt.zero_grad()
    train.latent_objective(model, rows, ids, ids, None, None, args, series)[0].backward()
    return float(model.transformer.forecast_query.grad.abs().max())


@pytest.fixture(scope="module")
def first_bound():
    """(args, the bound, the state of the generator after the pass of the bound) of the gradient-bound test. Its 3
    cases start with the same model, rows and seeds: thus they share the pass of the bound, which changes no weight."""
    args = train.parse_args(BOUNDED)
    args.missing = "zeros"
    model, opt, full, series, ids = bounded_run(args)
    bound = 10 * largest_gradient(model, opt, full, ids, args, series)
    return args, bound, torch.get_rng_state()


@pytest.mark.group("bounded")
@pytest.mark.parametrize("late", ["covariate", "target", "zeros"])
def test_the_gradient_of_forecast_query_stays_bounded_when_a_row_starts_after_its_series(late, first_bound):
    """The rules before #518 (a save of that code). A row that starts after its series has query tokens with no
    valid key of their row before their block. forecast_query is 0 at init: such a token stays 0 in the forecaster,
    and the RMSNorm of 0 multiplies a gradient by 1 / sqrt(eps) = 1,000 at each layer. The run
    timestral_w4096_align_cov_rep1c had an inf AdamW state of forecast_query (#513, round 4). In 3 AdamW steps, the
    gradient of forecast_query stays below 10 times its gradient on the same rows with no late start, and each AdamW
    state stays finite. zeros: a covariate row of zeros only (round 2). The rules of Timestral keep such a token active
    (test_a_query_token_of_a_row_that_starts_after_its_series_stays_active). The 3 cases share the pass of the bound
    of step 1 (first_bound): thus each step has the numbers of the code before."""
    args, bound, after_bound = first_bound
    model, opt, full, series, ids = bounded_run(args)
    x = full.clone()
    row, values = {"covariate": (1, 80), "target": (0, 48), "zeros": (1, 128)}[late]
    x[row, :values] = 0.0
    torch.set_rng_state(after_bound)
    for step in range(3):
        if step:
            bound = 10 * largest_gradient(model, opt, full, ids, args, series)
        assert largest_gradient(model, opt, x, ids, args, series) <= bound
        opt.step()
    assert all(bool(v.isfinite().all()) for state in opt.state.values() for v in state.values() if v.dim())


def test_a_target_block_reads_no_covariate_value_inside_it_and_a_covariate_reads_no_target(tiny):
    """The leak test: the gradient of the forecasts of a block of a target row to the covariate values from the
    start of that block on is 0. Before the block, it is not 0: the target reads its covariate."""
    model = tiny()
    x = torch.randn(3, 128, 1).cumsum(1).requires_grad_(True)
    series = series_of([0, 0, 1], [data.ROLE_TARGET, data.ROLE_PAST_COV, data.ROLE_TARGET])
    torch.manual_seed(5)
    h, pad = latents(model, x, series)
    q, anchor, _ = model.tiled_queries(h, pad, series=series)
    b = int(anchor[0, -1])
    assert b >= 2
    grad, = torch.autograd.grad(q[0, anchor[0] == b].sum(), x, retain_graph=True)
    assert not grad[1, b * model.W:].any() and grad[1, :b * model.W].abs().sum() > 0
    assert not grad[2].any()                                                   # no other series
    grad, = torch.autograd.grad(h[1].sum() + q[1].sum(), x)
    assert not grad[0].any() and grad[1].abs().sum() > 0                       # the covariate reads no target


def test_without_series_the_variate_attention_reads_its_own_row(tiny):
    model = tiny()
    x = torch.randn(3, 128, 1)
    alone, _ = latents(model, x, None)
    one_each, _ = latents(model, x, series_of([0, 1, 2], [0, 0, 0]))
    assert torch.allclose(alone, one_each, atol=1e-5)


# ----------------------------------------------------------------------------- the losses

def test_a_covariate_row_is_no_anchor_of_l_align_and_stays_in_l_rep_and_sigreg(tiny):
    model = tiny()
    torch.manual_seed(1)
    x = torch.randn(4, 128, 1).cumsum(1)
    series = series_of([0, 0, 1, 2], [0, 1, 0, 0])
    h, pad = latents(model, x, series)
    h4, pad4 = h.unsqueeze(2), pad.unsqueeze(2)
    f, no_forecast = train.query_forecasts(model, h4, pad4, series=series)
    assert no_forecast[1].all() and not no_forecast[0, :-1].all()
    f = f.detach().requires_grad_(True)
    hh = h4.detach().requires_grad_(True)
    teacher = torch.randn_like(hh)
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--covariates"])
    terms, total = train.pooled_terms(f, no_forecast, hh, teacher, pad4, args)
    g_align, = torch.autograd.grad(terms["l_align"], f, retain_graph=True)
    assert not g_align[1].any() and g_align[0].abs().sum() > 0
    g_rep, = torch.autograd.grad(terms["l_rep"], hh, retain_graph=True)
    assert g_rep[1].abs().sum() > 0
    g_sig, = torch.autograd.grad(L.sigreg(hh, pad4), hh)
    assert g_sig[1].abs().sum() > 0


@pytest.mark.parametrize("missing, blank", [("timestral", math.nan), ("zeros", 0.0)])
@pytest.mark.parametrize("loss", ["align", "contrastive"])
def test_a_padding_row_gets_no_loss_and_no_gradient(loss, missing, blank, tiny, monkeypatch):
    """A training step with a padding row (a target, a series of its own: collate_draws): NaN only, or zeros only
    with the rules before #518. The loss and the gradients are finite. Each patch of the row is padding, and no term
    of the loss reads its latents e and h or its query tokens."""
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    model = tiny(missing=missing).train()
    x = torch.randn(4, 128, 1).cumsum(1) + 10.0
    x[3] = blank
    series = series_of([0, 0, 1, -1], [t, c, t, t])
    seen, forward, tiled = {}, model.forward, model.tiled_queries

    def keep(name, z):
        z.retain_grad()
        seen[name] = z
        return z

    def spy_forward(*a, **k):
        f, h, e = forward(*a, **k)
        return f, keep("h", h), keep("e", e)

    def spy_tiled(*a, **k):
        q, anchor, active = tiled(*a, **k)
        return keep("q", q), anchor, active
    monkeypatch.setattr(model, "forward", spy_forward)
    monkeypatch.setattr(model, "tiled_queries", spy_tiled)
    ids = torch.zeros(4, dtype=torch.long)
    args = train.parse_args(["--arch", "timestral", "--query-tokens", "--covariates", "--loss", loss])
    total, _, pad = train.latent_objective(model, x, ids, ids, None, None, args, series)
    total.backward()
    assert bool(total.isfinite()) and all(bool(p.grad.isfinite().all()) for p in model.parameters()
                                          if p.grad is not None)
    assert pad[3].all() and not pad[:3].all()
    for name in ("e", "h", "q"):
        grad = seen[name].grad
        assert not grad[3].any() and grad[:3].abs().sum() > 0, name


def rep_case(B=2, T=3, H=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(B, T, 1, H, generator=g).requires_grad_(True)
    teacher = torch.randn(B, T, 1, H, generator=g).requires_grad_(True)
    pad = torch.zeros(B, T, 1, dtype=torch.bool)
    pad[1:, 0] = True                     # the second row starts at time 1
    return h, teacher, pad


def test_the_pair_positive_of_l_rep_is_the_default_bit_for_bit():
    h, teacher, pad = rep_case()
    assert torch.equal(L.rep_loss(h, teacher, pad, 1.0), L.rep_loss(h, teacher, pad, 1.0, positive="pair"))


def test_the_constant_positive_of_l_rep_against_a_direct_computation():
    """L_rep = log(e^(1/tau) + N) - 1/tau for each real anchor, N the pooled sum of the negatives of the real
    anchors of its time (the times family and the series family)."""
    h, teacher, pad = rep_case()
    tau, negatives = 0.5, ("times", "series")
    got = L.rep_loss(h, teacher, pad, tau, negatives, positive="constant").detach()
    a = torch.nn.functional.normalize(h.detach(), dim=-1)[:, :, 0]
    k = torch.nn.functional.normalize(teacher.detach(), dim=-1)[:, :, 0]
    B, T = a.shape[:2]
    real = ~pad[:, :, 0]
    out = []
    for t in range(T - 1):
        pooled = 0.0
        for b in range(B):
            if not real[b, t]:
                continue
            pooled += sum(math.exp(float(a[b, t] @ k[b, l]) / tau) for l in range(T) if l != t and real[b, l])
            pooled += sum(math.exp(float(a[b, t] @ k[o, l]) / tau)
                          for o in range(B) if o != b for l in range(T) if real[o, l])
        out += [math.log(math.exp(1 / tau) + pooled) - 1 / tau for b in range(B) if real[b, t]]
    assert math.isclose(float(got), sum(out) / len(out), rel_tol=1e-5)
    assert float(got) >= 0.0


def test_no_gradient_goes_through_the_positive_pair_of_the_constant_mode():
    # One anchor (t = 0) and the times family: the key h^T_0 is only its positive key.
    h, teacher, pad = rep_case(B=1, T=2)
    for positive, zero in (("constant", True), ("pair", False)):
        g, = torch.autograd.grad(L.rep_loss(h, teacher, pad, 1.0, ("times",), positive=positive), teacher)
        assert (not g[:, 0].any()) == zero and g[:, 1].abs().sum() > 0


# ----------------------------------------------------------------------------- the flags and a training

@pytest.mark.parametrize("flags, error", [
    (["--covariates"], "needs --arch timestral --query-tokens"),
    (["--arch", "timestral", "--covariates"], "needs --arch timestral --query-tokens"),
    (["--arch", "timestral", "--query-tokens", "--covariates", "--channels", "2"], "one row for each variate"),
    (["--rep-positive", "constant", "--loss", "contrastive"], "--rep-positive needs --loss align"),
    (["--rep-positive", "constant", "--rep-weight", "0"], "a weight of L_rep above 0")])
def test_the_limits_of_the_flags(flags, error, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(flags)
    assert error in capsys.readouterr().err


def test_the_defaults_of_the_flags():
    args = train.parse_args([])
    assert (args.covariates, args.rep_positive) == (False, "pair")


# The flags of the contrastive run with covariates of #518, on a small model and a small batch. Forecast blocks of 1
# to 2 patches, as the window of 256 values before #534 (the default block of 64 values is 1 patch).
CONTRASTIVE = ["--arch", "timestral", "--query-tokens", "--covariates", "--loss", "contrastive", "--contrastive-weight",
               "20", "--sigreg-e", "0.025", "--sigreg-h", "0.25", "--tau", "2.5", "--forecast-negatives", "matched",
               "--window", "64", "--forecast-block", "2", "--width", "8", "--heads", "1", "--encoder-layers", "2",
               "--forecaster-layers", "2", "--batch-size", "8", "--composite-ratio", "0.25", "--crossfade-ratio",
               "0.25", "--device", "cpu", "--compile", "false"]


@pytest.fixture(scope="module")
def contrastive_batch(corpus):
    """The first batch (x, freq, seasonality, group ids, roles) of the corpus with covariates at the seed 0 and the
    rules of a run of CONTRASTIVE. The stream reads no generator of torch: thus the 2 cases of
    test_a_contrastive_step_with_covariates read the same batch, and their models get the same draws."""
    index, root = corpus
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        return next(data.batches(8, "timestral", 0.0, 0.25, 0.25, 0, seed=0, index=index, root=root, window=64,
                                 covariates=True, missing=train.parse_args(CONTRASTIVE).missing))


@pytest.fixture(scope="module")
def contrastive_model():
    """(the model of CONTRASTIVE at the seed 1, the state of the generator after its build). train.build reads no flag
    of a loss: the 2 cases of test_a_contrastive_step_with_covariates get the same weights, as with a build of their
    own. A step with no optimizer step changes no weight. At the seed 1, the step draws a forecast block of 2 patches
    for the series of 2 targets and 1 past covariate (the seed 0 draws blocks of 1 patch only)."""
    torch.manual_seed(1)
    model, _ = train.build(train.parse_args(CONTRASTIVE), torch.device("cpu"))
    return model, torch.get_rng_state()


@pytest.mark.group("bounded")
@pytest.mark.parametrize("pair", ["true", "false"])
def test_a_contrastive_step_with_covariates(pair, contrastive_batch, contrastive_model, monkeypatch):
    """One training step of the contrastive loss with covariates on the corpus with covariates. The first batch has
    a series of 2 targets and 1 past covariate. A past covariate row is an anchor h_t only: it has no forecast pair,
    and no f side in the pooled negatives. Thus the anchors f_t are fewer than the anchors h_t, and K_f is less than
    K_h. Each gradient is finite, and the parts of l_joint add up to it. l_joint gives no gradient to the forecasts of
    the covariate row. It gives a gradient to its h: from its representation pair, and in the 2 modes from its h
    negatives in the pooled negatives of its time."""
    args = train.parse_args(CONTRASTIVE + ["--representation-pair", pair])
    model, state = contrastive_model
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(state)
    x, freq, seasonality, group_ids, roles = contrastive_batch
    series = M.Series(group_ids, roles, "cpu")
    covariate = series.covariate()
    assert covariate.sum() == 1 and group_ids[:3].tolist() == [0, 0, 0]
    seen, forecasts = {}, train.query_forecasts

    def spy(model, h, *a):
        f, no_forecast = forecasts(model, h, *a)
        seen.update(h=h, f=f, no_forecast=no_forecast)
        return f, no_forecast
    monkeypatch.setattr(train, "query_forecasts", spy)
    blocks = M.Series.blocks
    monkeypatch.setattr(M.Series, "blocks", lambda *a: seen.setdefault("blocks", blocks(*a)))
    total, terms, pad = train.latent_objective(model.train(), x, freq, seasonality, None, None, args, series)
    anchor, active = seen["blocks"]
    assert (active[:3, 1:] & (anchor[:3, 1:] == anchor[:3, :-1])).any(dim=1).all()   # the series has a block of 2
    g_h, g_f = torch.autograd.grad(terms["l_joint"], [seen["h"], seen["f"]], retain_graph=True)
    assert g_h[covariate].abs().sum() > 0 and not g_f[covariate].any() and g_f[~covariate].abs().sum() > 0
    total.backward()
    assert all(bool(p.grad.isfinite().all()) for p in model.parameters() if p.grad is not None)
    parts = terms["l_floor"] + terms["gap_forecast"] + terms["gap_latent"] + terms["gap_negatives"]
    torch.testing.assert_close(parts, terms["l_joint"])
    keep_h = ~(pad[:, :-1] | pad[:, 1:])
    keep_f = keep_h & ~seen["no_forecast"][:, :-1]
    assert keep_f.sum() < keep_h.sum() and keep_h[covariate].any() and not keep_f[covariate].any()
    assert terms["k_f"] < terms["k_h"]


RUN = 64   # the window of the runs: 4 patches
BATCH = 5   # 3 real rows (the largest draw of the corpus), 1 composite row and 1 crossfade row


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    """(the folder, stdout) of 2 steps of a tiny backbone with --covariates and the constant positive of L_rep. Its 2 + 2
    layers have the variate attention in block 4: the multivariate score reads it. Step 2 is a step after the first
    batch, with no mixup. At the seed 23, the composite rows of the 2 steps have each kind of part: one has no part on
    (then one part comes on), and one has an ARMA part with its cumulative sum and the orders 1 and 2 (or more)."""
    import contextlib
    import io
    index, root = corpus
    path, out = tmp_path_factory.mktemp("trained"), io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(out):
        mp.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        torch.manual_seed(0)
        train.main(["--arch", "timestral", "--query-tokens", "--covariates", "--rep-weight", "1", "--rep-positive",
                    "constant", "--window", str(RUN), "--width", "8", "--heads", "1", "--encoder-layers", "2",
                    "--forecaster-layers", "2", "--steps", "2", "--batch-size", str(BATCH), "--composite-ratio",
                    "0.25", "--crossfade-ratio", "0.25", "--seed", "23", "--warmup", "1", "--device", "cpu",
                    "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t", "--save-dir",
                    str(path), "--data-root", root, "--data-index", index])
    return path, out.getvalue()


def test_a_training_with_covariates_and_the_constant_positive(trained):
    path, out = trained
    assert "first batch: " in out and " past covariate rows" in out
    rows = (path / "t_losses.csv").read_text().splitlines()
    header = rows[0].split(",")
    assert len(rows) == 3 and {"l_rep", "l_align", "sigreg_e", "sigreg_h"} <= set(header)
    assert all(math.isfinite(float(r.split(",")[header.index(k)])) for r in rows[1:] for k in ("loss", "l_rep"))


@pytest.mark.group("bounded")
def test_a_mixup_step_keeps_the_rows_the_roles_and_the_series_ids_of_the_draws(corpus, tmp_path, monkeypatch):
    """One training step of --covariates with the mixup (--mixup-p 1). The real rows of the step are the first batch
    of real_draw_batches, with its series ids and roles. The synthetic rows after them are targets, each a series of
    its own. The mixup mixes each row with a partner row at the same time index. The loss reads the mixed rows and
    the series ids and roles of the step. At the seed 33, the composite row has no part on, then a free wave comes
    on."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    index, root = corpus
    steps, mixes, calls = [], [], []
    batches, mixup, objective = data.batches, train.mixup, train.latent_objective

    def spy_batches(*a, **k):
        return (steps.append(b) or b for b in batches(*a, **k))

    def spy_mixup(x, *a):
        state = torch.get_rng_state()
        out = mixup(x, *a)
        mixes.append((x, out[0], state))
        return out

    def spy_objective(model, x, *a):
        calls.append((x, a[-1]))
        return objective(model, x, *a)
    monkeypatch.setattr(data, "batches", spy_batches)
    monkeypatch.setattr(train, "mixup", spy_mixup)
    monkeypatch.setattr(train, "latent_objective", spy_objective)
    argv = ["--arch", "timestral", "--query-tokens", "--covariates", "--mixup-p", "1", "--window", str(RUN),
            "--width", "8", "--heads", "1", "--encoder-layers", "1", "--forecaster-layers", "1", "--steps", "1",
            "--batch-size", str(BATCH), "--composite-ratio", "0.25", "--crossfade-ratio", "0.25", "--seed", "33",
            "--device", "cpu", "--save-every", "1000", "--save-at", "", "--run-name", "m", "--save-dir", str(tmp_path),
            "--data-root", root, "--data-index", index]
    train.main(argv)
    args = train.parse_args(argv)
    real = data.step_rows(BATCH, mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                          crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)["real"]
    (x, freq, seasonality, group_ids, roles), = steps
    draw = next(data.real_draw_batches(real, [args.seed, 0], index, root, args.window))
    assert x.shape == (BATCH, RUN, 1)
    same(x[:real], draw[0])
    for got, want in zip((freq, seasonality, group_ids, roles), draw[1:]):
        assert torch.equal(got[:real], want)
    later = group_ids[real:].tolist()
    assert bool((roles[real:] == data.ROLE_TARGET).all())
    assert len(set(later)) == BATCH - real and not set(later) & set(group_ids[:real].tolist())
    (before, after, state), = mixes
    same(before.abs(), x.abs())                                     # the rows of the step, after the sign flip
    with torch.random.fork_rng(devices=[]):                        # the draws of the mixup again
        torch.set_rng_state(state)
        torch.rand(())
        a = float(torch.distributions.Beta(train.MIXUP_ALPHA, train.MIXUP_ALPHA).sample())
        partner = torch.randperm(BATCH)
    # The rules of Timestral (#518): a value is NaN when it is NaN in one of the 2 rows.
    same(after, a * before + (1 - a) * before[partner])
    (seen, series), = calls
    same(seen, after)
    assert torch.equal(series.ids, group_ids) and torch.equal(series.roles, roles)


# ----------------------------------------------------------------------------- the head and the score

def test_the_loss_of_the_head_reads_the_target_rows_only(tiny):
    import train_head
    model = tiny()
    x = torch.randn(2, 128, 1).cumsum(1)
    series = series_of([0, 0], [data.ROLE_TARGET, data.ROLE_PAST_COV])
    x_norm, keep = train_head.normalise(model, x)
    h, pad = latents(model, x, series)
    _, [(values, kept)] = train_head.query_pass(model, h, pad.unsqueeze(2), x, x_norm, keep, None, series)
    assert kept[0].any() and not kept[1].any()


def test_a_head_with_covariates(trained, corpus, tmp_path, monkeypatch):
    """2 steps of the head, as before #534: the loss of each step is finite (the second step reads the head after its
    first optimizer update), and after the last update each weight of the save is finite."""
    import train_head
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    index, root = corpus
    train_head.main(["--backbone", str(trained[0] / "t_final.pth"), "--covariates", "--head", "resblock",
                     "--steps", "2", "--batch-size", "3", "--device", "cpu", "--run-name", "h", "--save-dir",
                     str(tmp_path), "--data-root", root, "--data-index", index])
    rows = (tmp_path / "h_losses.csv").read_text().splitlines()   # a step with a loss that is not finite writes no row
    assert len(rows) == 3 and all(math.isfinite(float(r.split(",")[1])) for r in rows[1:])
    assert all(bool(torch.isfinite(w).all()) for w in torch.load(tmp_path / "h_final.pth").values())


def gift_eval_data(folder):
    """2 configurations in the layout of GIFT-Eval: bizitobs_l2c/H (2 series of 2 variates and 1 past covariate)
    and m4_hourly (the hourly series of the corpus of the tests, 1 variate and no covariate)."""
    import datasets
    import pandas as pd
    rng = np.random.default_rng(0)
    covariate = rng.standard_normal((2, 1, 400)).cumsum(-1)
    target = np.concatenate([covariate + 0.1 * rng.standard_normal((2, 1, 400)),
                             rng.standard_normal((2, 1, 400)).cumsum(-1)], axis=1)
    features = datasets.Features({"item_id": datasets.Value("string"), "start": datasets.Value("timestamp[s]"),
                                  "freq": datasets.Value("string"),
                                  "target": datasets.Sequence(datasets.Sequence(datasets.Value("float32"))),
                                  "past_feat_dynamic_real": datasets.Sequence(datasets.Sequence(
                                      datasets.Value("float32")))})
    datasets.Dataset.from_dict({"item_id": ["a", "b"], "start": [pd.Timestamp("2020-01-01")] * 2, "freq": ["H"] * 2,
                                "target": target.astype(np.float32).tolist(),
                                "past_feat_dynamic_real": covariate.astype(np.float32).tolist()},
                               features=features).save_to_disk(str(folder / "bizitobs_l2c" / "H"))
    arrow = DATA / "corpus" / "tiny_hourly" / "data-00000-of-00001.arrow"
    datasets.Dataset.from_file(str(arrow)).save_to_disk(str(folder / "m4_hourly"))


@pytest.mark.filterwarnings("ignore::FutureWarning")   # as score.py: pandas gives a warning for the frequency names
def test_the_multivariate_score_of_a_series_with_a_covariate(trained, corpus, tmp_path, monkeypatch):
    import score
    import train_head
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
    gift_eval_data(tmp_path / "gift")
    monkeypatch.setenv("GIFT_EVAL", str(tmp_path / "gift"))
    backbone = str(trained[0] / "t_final.pth")
    train_head.main(["--backbone", backbone, "--covariates", "--steps", "1", "--batch-size", "3", "--device", "cpu",
                     "--run-name", "h", "--save-dir", str(tmp_path), "--data-root", corpus[1], "--data-index",
                     corpus[0]])
    common = ["--backbone", backbone, "--head", str(tmp_path / "h_final.pth"), "--configs",
              "^(m4_hourly|bizitobs_l2c/H)/short$", "--data", str(tmp_path / "gift"), "--device", "cpu"]
    score.main(common + ["--out", str(tmp_path / "uni")])
    score.main(common + ["--out", str(tmp_path / "multi"), "--mode", "multivariate", "--copy-from",
                         str(tmp_path / "uni" / "all_results.csv")])
    uni, multi = (score.read_rows(tmp_path / d / "all_results.csv") for d in ("uni", "multi"))
    assert set(uni) == set(multi) == {"m4_hourly/H/short", "bizitobs_l2c/H/short"}
    assert multi["m4_hourly/H/short"] == uni["m4_hourly/H/short"]          # copied
    assert multi["bizitobs_l2c/H/short"] != uni["bizitobs_l2c/H/short"]
    assert all(math.isfinite(float(v)) for v in multi["bizitobs_l2c/H/short"][2:13])
    assert (tmp_path / "multi" / "context.txt").read_text().strip() == f"{RUN} multivariate decode timestral"


def test_a_past_covariate_row_is_blank_after_the_context_of_the_rollout(monkeypatch):
    """roll_out alone (score.py --mode multivariate): the latents of a past covariate row after the context are no
    keys (timestral forecaster.py, _block_ar_decode). A series of 2 targets and 2 past covariates, 3 passes of 2 query
    tokens. When the covariate forecasts change, and thus the covariate latents of the next passes, the target
    forecasts stay the same, bit for bit. When a covariate latent in the context changes, the target forecasts
    change: the target reads its covariates."""
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    model = tiny_backbone(block_size=2)
    torch.manual_seed(2)
    x = torch.randn(4, 128, 1).cumsum(1)
    series = series_of([0, 0, 0, 0], [t, t, c, c])
    h, pad = latents(model, x, series)
    base = model.roll_out(h, ~pad, 6, series)
    context = h.clone()
    context[2, -1] = -h[2, -1]
    changed = model.roll_out(context, ~pad, 6, series)
    assert (changed[:2] - base[:2]).abs().max() > 0.01            # the target reads its covariates
    block = model.forecast_block

    def other_covariate_forecasts(*a):
        tokens = block(*a)
        tokens[2:] = torch.randn_like(tokens[2:])
        return tokens
    monkeypatch.setattr(model, "forecast_block", other_covariate_forecasts)
    other = model.roll_out(h, ~pad, 6, series)
    assert (other[2:] - base[2:]).abs().max() > 0.01              # other covariate forecasts
    assert (other[:2] - base[:2]).abs().max() == 0                # the same target forecasts, bit for bit


@torch.no_grad()
def test_a_score_pass_with_covariates_gives_the_query_tokens_of_the_training_for_the_same_block():
    """roll_out with a series (score.py --mode multivariate) gives the query tokens of a training pass (queries, with
    the series and reading_queries as tiled_queries) for the same block. Series 0: a target that starts at patch 9
    (as the targets of the bitbrains windows with the largest multivariate MASE, #513 round 5), a target and a past
    covariate that start at patch 0, and a past covariate of zeros only. Series 1: a target alone. The rows with a
    valid key before the block are compared: a row with none has no forecast to give."""
    t, c = data.ROLE_TARGET, data.ROLE_PAST_COV
    model = tiny_backbone(window=16)
    T, K = model.window, model.block_size                 # 16 patches in blocks of 4
    x = torch.randn(5, T * model.W, 1).cumsum(1) + 10.0
    x[0, :9 * model.W] = 0.0
    x[3] = 0.0
    series = series_of([0, 0, 0, 0, 1], [t, t, c, c, t])
    h, pad = latents(model, x, series)
    valid = TB.key_validity(pad)
    anchor, active = TB.shifted_blocks(5, T, K, 0)
    q = model.queries(h, valid, anchor, TB.reading_queries(anchor, active, valid), series)
    for start, rows in ((T - 2 * K, [1, 2, 4]), (T - K, [0, 1, 2, 4])):
        rolled = model.roll_out(h[:, :start], ~pad[:, :start], K, series)
        torch.testing.assert_close(rolled[rows], q[rows, start:start + K], rtol=1e-5, atol=1e-5)
