"""The measures of latent_metrics.py on data with a known answer: the quality of one latent, the likeness of 2 latents,
and the map from one latent to the other.

The probes take most of the time. A search of C fits each value of its grid on each fold, and each draw of an interval
calls balanced_accuracy_score. Thus:
- A module fixture holds a fit that several tests read. The tests of a fixture are in one group (the group mark).
- A test of the drop of a class, of the halves of the split function or of the folds of the search fits all the probes,
  as before #534: an error of a fit after a drop, on other halves or on folds by series stops the test. Its data are
  smaller.
- A test that reads no interval of the accuracy takes 1 draw of it (draws).
The groups divide the CPU time of the file into parts of about the same size, and the parts run in parallel workers."""
import sys
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import latent_metrics as LM  # noqa: E402


def rotation(d, seed=0):
    """A random orthogonal matrix [d, d]."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def gaussian(n, d, seed=1):
    return np.random.default_rng(seed).normal(size=(n, d))


# ----------------------------------------------------------------------------- the normalizations

def test_the_unit_sphere_gives_rows_of_norm_1_and_keeps_a_zero_row():
    z = np.vstack([gaussian(5, 4), np.zeros((1, 4))])
    out = LM.unit_sphere(z)
    np.testing.assert_allclose(np.linalg.norm(out[:5], axis=1), 1.0)
    np.testing.assert_array_equal(out[5], 0.0)
    np.testing.assert_allclose(out[0] * np.linalg.norm(z[0]), z[0])


def test_the_zero_padding_adds_zero_columns_and_keeps_the_norms():
    z = gaussian(6, 192)
    padded = LM.zero_pad(z, 256)
    assert padded.shape == (6, 256)
    np.testing.assert_array_equal(padded[:, :192], z)
    np.testing.assert_array_equal(padded[:, 192:], 0.0)
    np.testing.assert_allclose(np.linalg.norm(padded, axis=1), np.linalg.norm(z, axis=1))
    np.testing.assert_array_equal(LM.zero_pad(z, 192), z)
    with pytest.raises(ValueError):
        LM.zero_pad(z, 100)


def test_the_centered_normalization_reads_the_mean_of_the_fit_rows_only():
    z = gaussian(10, 3) + 5.0
    fit = np.arange(10) < 6
    out = LM.normalize(z, fit, "centered")
    np.testing.assert_allclose(out, LM.unit_sphere(z - z[fit].mean(axis=0)))
    np.testing.assert_allclose(LM.normalize(z, fit, "sphere"), LM.unit_sphere(z))
    with pytest.raises(ValueError):
        LM.normalize(z, fit, "other")


# ----------------------------------------------------------------------------- the groups of the rows

def test_the_linked_groups_join_the_rows_that_share_a_series_or_a_window():
    """Rows 0 and 1 share the series a, rows 1 and 2 the window y, rows 3 and 5 the window z. Row 4 is alone."""
    series = np.array(["a", "a", "b", "c", "d", "e"])
    window = np.array(["x", "y", "y", "z", "w", "z"])
    groups = LM.linked_groups(series, window)
    assert groups[0] == groups[1] == groups[2] and groups[3] == groups[5]
    assert len({groups[0], groups[3], groups[4]}) == 3
    single = LM.linked_groups(np.array([3, 1, 3, 2]))
    assert single[0] == single[2] and len(set(single)) == 3


def test_the_half_split_puts_each_class_of_2_groups_on_both_sides():
    """20 classes of 2 groups each. StratifiedGroupKFold(shuffle=True) of scikit-learn 1.7.2 shuffles the class counts
    of the groups but not the groups: its halves miss some classes."""
    labels = np.repeat(np.arange(20), 6)
    groups = np.repeat(np.arange(40), 3)
    tests = set()
    for seed in range(10):
        fit, test = LM.half_split(labels, groups, seed)
        assert set(labels[fit]) == set(labels[test]) == set(range(20)), seed
        assert not set(groups[fit]) & set(groups[test])
        tests.add(tuple(test))
    assert len(tests) > 1   # the seed changes the split


def test_the_stratified_group_folds_give_each_row_to_one_test_fold():
    labels = np.repeat(np.arange(4), 30)
    groups = np.repeat(np.arange(40), 3)
    splits = LM.stratified_group_folds(labels, groups, 3, seed=0)
    assert len(splits) == 3
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in splits])), np.arange(120))
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])
        assert set(labels[train]) == set(labels[test]) == set(range(4))


def test_the_random_half_split_moves_the_groups_that_the_half_split_keeps_on_one_side():
    """8 groups of one class each, all of different sizes. StratifiedGroupKFold sorts the groups by size: the seed of
    half_split moves only groups of equal size (on the 27 datasets of #525, never a group of Energy or Transport)."""
    groups = np.repeat(np.arange(8), np.arange(10, 90, 10))
    labels = np.array(["a", "b"])[groups % 2]
    tests = lambda split: {tuple(np.unique(groups[split(labels, groups, seed)[1]])) for seed in range(20)}
    assert len(tests(LM.half_split)) == 1
    assert len(tests(LM.random_half_split)) > 5


def test_the_random_half_split_holds_out_half_of_the_groups_of_each_class():
    """a: groups 0 to 3, b: groups 4 to 8, c: group 9. Group 4 holds 2 rows of b and 1 row of a: it goes with b. The
    test half takes 2 groups of a, 2 of b (the fit half takes the odd group) and none of c."""
    groups = np.repeat(np.arange(10), 3)
    labels = np.array(list("aaaabbbbbc"))[groups]
    labels[12] = "a"
    tests = set()
    for seed in range(10):
        fit, test = LM.random_half_split(labels, groups, seed)
        assert sorted(np.concatenate([fit, test])) == list(range(30)) and not set(groups[fit]) & set(groups[test])
        held = set(groups[test])
        assert (len(held & {0, 1, 2, 3}), len(held & {4, 5, 6, 7, 8}), 9 in held) == (2, 2, False), seed
        tests.add(tuple(test))
    assert len(tests) > 1
    again = LM.random_half_split(labels, groups, 3)
    np.testing.assert_array_equal(LM.random_half_split(labels, groups, 3)[1], again[1])   # the seed gives the split


# ----------------------------------------------------------------------------- the quality of one latent

def test_the_covariance_spectrum_gives_the_variances_of_independent_columns():
    z = gaussian(200_000, 3) * np.array([1.0, 3.0, 2.0])
    np.testing.assert_allclose(LM.covariance_spectrum(z), [9.0, 4.0, 1.0], rtol=0.02)


def test_rankme_of_a_rank_k_matrix_is_near_k():
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.normal(size=(500, 7)))
    v, _ = np.linalg.qr(rng.normal(size=(64, 7)))
    assert LM.rankme(u @ v.T) == pytest.approx(7.0, abs=1e-3)   # 7 equal singular values
    random_rank_7 = rng.normal(size=(500, 7)) @ rng.normal(size=(7, 64))
    assert 5.6 < LM.rankme(random_rank_7) <= 7.0
    assert LM.rankme(gaussian(4000, 16)) == pytest.approx(16.0, rel=0.02)


def test_rankme_reads_the_singular_values_of_the_rows_as_they_are():
    """diag(3, 1): the singular values 3 and 1 give the shares 3/4 and 1/4. Centered rows give rank 1, and the squares
    of the singular values give the shares 9/10 and 1/10."""
    shares = np.array([0.75, 0.25])
    assert LM.rankme(np.diag([3.0, 1.0])) == pytest.approx(np.exp(-(shares * np.log(shares)).sum()), rel=1e-5)


# ----------------------------------------------------------------------------- the likeness of 2 latents

def test_cka_of_x_and_a_rotation_of_x_is_1():
    x = gaussian(300, 16)
    assert LM.linear_cka(x, x @ rotation(16)) == pytest.approx(1.0, abs=1e-10)
    assert LM.linear_cka(x, 3.0 * x + 7.0) == pytest.approx(1.0, abs=1e-10)   # a scale and a shift


def test_cka_of_independent_latents_is_near_0():
    assert LM.linear_cka(gaussian(5000, 8, seed=1), gaussian(5000, 8, seed=2)) < 0.01


def test_the_weighted_cka_is_the_cka_of_the_repeated_rows():
    x, y = gaussian(50, 4), gaussian(50, 3, seed=2)
    counts = np.random.default_rng(0).integers(0, 4, 50)
    expected = LM.linear_cka(np.repeat(x, counts, axis=0), np.repeat(y, counts, axis=0))
    assert LM.weighted_cka(x, y, counts.astype(float)) == pytest.approx(expected, rel=1e-10)


def sample(n, seed):
    """(x, y) of n rows: y holds half of the columns of x, with noise."""
    x = gaussian(n, 6, seed=seed)
    return x, x[:, :3] + gaussian(n, 3, seed=seed + 1000)


@pytest.mark.group("intervals")
def test_the_cka_interval_is_centered_on_the_value_and_gives_the_spread_of_other_samples():
    """The interval of one sample against the CKA of 100 other samples of the same law. Each row is its own series."""
    x, y = sample(400, 0)
    value = LM.linear_cka(x, y)
    low, high = LM.cka_interval(x, y, np.arange(400), draws=200, seed=0)
    assert (low + high) / 2 == pytest.approx(value)
    spread = np.std([LM.linear_cka(*sample(400, seed)) for seed in range(1, 101)])
    assert 0.5 < (high - low) / (2 * 1.96 * spread) < 2.0
    assert LM.cka_interval(x, y, np.arange(400), draws=200, seed=0) == (low, high)


def repeated_sample(series, copies, seed):
    """(x, y, groups): sample(series, seed) with each row in ``copies`` near copies, one series for each row."""
    x, y = sample(series, seed)
    groups = np.repeat(np.arange(series), copies)
    noise = lambda d, s: 0.01 * gaussian(series * copies, d, seed=seed + s)
    return x[groups] + noise(6, 2000), y[groups] + noise(3, 3000), groups


@pytest.mark.group("intervals")
def test_the_cka_interval_draws_whole_series():
    """Each series holds 4 near copies of one row. A draw of the rows takes the copies as independent windows: its
    interval is about 2 times too narrow. A draw of the series gives the spread of the CKA over other samples."""
    x, y, groups = repeated_sample(150, 4, 0)
    low, high = LM.cka_interval(x, y, groups, draws=200, seed=0)
    row_low, row_high = LM.cka_interval(x, y, np.arange(len(x)), draws=200, seed=0)
    assert (low + high) / 2 == pytest.approx(LM.linear_cka(x, y))
    assert high - low > 1.5 * (row_high - row_low)
    spread = np.std([LM.linear_cka(*repeated_sample(150, 4, seed)[:2]) for seed in range(1, 101)])
    assert 0.5 < (high - low) / (2 * 1.96 * spread) < 2.0


@pytest.mark.group("intervals")
def test_the_cka_interval_takes_the_normal_quantile_of_its_level():
    """The same draws give both intervals: their widths have the ratio of the normal quantiles of the 2 levels. Both
    widths are 2 z s with the same s, thus the ratio is exact for each count of draws (10 here)."""
    x, y = sample(400, 0)
    low, high = LM.cka_interval(x, y, np.arange(400), draws=10, seed=0, level=0.5)
    wide_low, wide_high = LM.cka_interval(x, y, np.arange(400), draws=10, seed=0, level=0.95)
    ratio = NormalDist().inv_cdf(0.75) / NormalDist().inv_cdf(0.975)
    assert (high - low) / (wide_high - wide_low) == pytest.approx(ratio, rel=1e-6)


def test_the_cka_map_gives_the_cka_of_each_pair_of_layers():
    xs = [gaussian(100, 4, seed=s) for s in range(3)]
    ys = [xs[1] @ rotation(4), gaussian(100, 5, seed=9)]
    out = LM.cka_map(xs, ys)
    assert out.shape == (3, 2)
    assert out[1, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(LM.linear_cka(xs[0], ys[1]))


def test_the_mutual_knn_alignment_is_1_for_a_rotation_and_at_chance_for_independent_latents():
    """600 rows for the chance, and the first 200 of them for the rotation. The blocks of 64 rows cut the 200 rows into
    4 blocks, the last one of 8 rows."""
    x = gaussian(600, 12)
    near = x[:200]
    assert LM.mutual_knn(near, near @ rotation(12), k=10) == pytest.approx(1.0)
    chance = 10 / 599
    assert LM.mutual_knn(x, gaussian(600, 12, seed=7), k=10) == pytest.approx(chance, abs=0.02)
    # The rows go in blocks: the blocks give the same neighbours.
    assert LM.mutual_knn(near, near @ rotation(12), k=10, block=64) == pytest.approx(1.0)


def test_the_neighbours_leave_out_the_rows_of_the_same_group():
    """Each series holds 3 near copies of one row. With no groups, the 2 other copies are the 2 nearest rows. 86 series
    give 258 rows, the smallest count of series with a row number of 9 bits: the copies of row 255 are the rows 256 and
    257. The blocks of 64 rows cut the 258 rows into 5 blocks, the last one of 2 rows."""
    groups = np.repeat(np.arange(86), 3)
    z = gaussian(86, 8)[groups] + 1e-6 * gaussian(258, 8, seed=3)
    assert np.all(groups[LM.neighbours(z, 2)] == groups[:, None])
    near = LM.neighbours(z, 5, groups)
    assert near.shape == (258, 5) and not np.any(groups[near] == groups[:, None])
    np.testing.assert_array_equal(np.sort(LM.neighbours(z, 5, groups, block=64), axis=1), np.sort(near, axis=1))
    with pytest.raises(ValueError):
        LM.neighbours(z[:6], 4, groups[:6])   # 3 candidates for each row


def test_the_knn_chance_counts_the_candidates_of_each_row():
    """A row is not a candidate of a row of its group. 2 independent latents share k / m of the k neighbours of a row
    with m candidates."""
    groups = np.array([0, 0, 0, 1, 2, 2])
    assert LM.knn_chance(groups, 2) == pytest.approx(np.mean(2 / np.array([3, 3, 3, 5, 4, 4])))
    assert LM.knn_chance(np.arange(10), 3) == pytest.approx(3 / 9)
    # 2 groups of 100 rows: each row has the 100 rows of the other group as candidates, not 199 rows.
    halves = np.repeat([0, 1], 100)
    values = [LM.mutual_knn(gaussian(200, 12, seed=s), gaussian(200, 12, seed=s + 50), 10, halves) for s in range(5)]
    assert np.mean(values) == pytest.approx(LM.knn_chance(halves, 10), abs=0.015)
    assert LM.knn_chance(halves, 10) == pytest.approx(0.1)


def copies_on_the_x_axis():
    """(z, groups, identity): row 0 on the x axis, then windows at the cosines 0.95, 0.89, 0.71, 0.71, 0.71, 0.45 and
    0 to row 0. Rows 3 and 5 are exact copies of one window, in one group. Row 4 is the mirror of row 3 across the x
    axis: its cosine is exactly that of rows 3 and 5."""
    z = np.array([[1, 0, 0], [3, 1, 0], [2, 1, 0], [1, 1, 0], [1, -1, 0], [1, 1, 0], [1, 2, 0], [0, 0, 1]], dtype=float)
    return z, np.array([0, 1, 2, 3, 4, 3, 6, 7]), np.array([0, 1, 2, 3, 4, 3, 6, 7])


def test_the_neighbours_give_one_place_to_a_set_of_exact_copies():
    """The k-th place of row 0 has a tie: the window of rows 3 and 5, and the window of row 4. The window of the first
    row takes it, as its first row. The copies take one place: the 5th place goes to row 6. Without the identity, the
    copies take 2 places."""
    z, groups, identity = copies_on_the_x_axis()
    np.testing.assert_array_equal(LM.neighbours(z, 3, groups, identity)[0], [1, 2, 3])
    np.testing.assert_array_equal(LM.neighbours(z, 5, groups, identity)[0], [1, 2, 3, 4, 6])
    np.testing.assert_array_equal(LM.neighbours(z, 5, groups)[0], [1, 2, 3, 4, 5])
    near = LM.neighbours(z, 5, groups, identity)
    assert not np.isin(5, near).any() and all(len(set(identity[row])) == 5 for row in near)
    with pytest.raises(ValueError):   # copies in 2 groups
        LM.neighbours(z, 3, np.arange(8), identity)


def test_the_mutual_knn_counts_a_set_of_exact_copies_once():
    """Rows 1 and 2 are exact copies of one window. Both latents find this window first for row 0, then 3 other
    windows that are not the same: 1 window in common of k = 4. Rows in place of windows count the copies 2 times."""
    near, far = np.array([[1, 0.3, 0, 0], [1, 0, 0.35, 0], [1, 0, 0, 0.4]]), np.eye(4)[1:]
    a = np.vstack([np.eye(4)[:1], [[1, 0.1, 0, 0]] * 2, near, far])
    b = np.vstack([np.eye(4)[:1], [[1, 0.1, 0, 0]] * 2, far, near])
    identity = np.array([0, 1, 1, 3, 4, 5, 6, 7, 8])
    first = lambda z, ids: LM.neighbours(z, 4, identity, ids)[:1]   # row 0 only, the copies in one group
    assert LM.knn_overlap(first(a, identity), first(b, identity)) == pytest.approx(1 / 4)
    assert LM.knn_overlap(first(a, None), first(b, None)) == pytest.approx(2 / 4)


def test_the_neighbours_match_a_search_by_brute_force():
    """300 rows: 260 random windows in 87 series, then 40 exact copies of some of them, each in a random series of 100.
    linked_groups joins the series of a window and the series of its copies. The brute force: the cosine of each row to
    the first row of each window (row w for the window w), without the windows of its group. The k first windows of
    each row by the cosine, then by the row number for equal cosines (np.lexsort, the last key first)."""
    rng = np.random.default_rng(5)
    window = np.concatenate([np.arange(260), rng.choice(260, 40)])
    series = np.concatenate([np.arange(260) // 3, rng.integers(0, 100, 40)])
    z = gaussian(260, 8, seed=6)[window]
    groups, k = LM.linked_groups(series, window), 6
    u = LM.unit_sphere(z)
    candidate = groups[:, None] != groups[None, :260]   # [300, 260]: the window w is not in the group of row i
    key = np.where(candidate, -(u @ u[:260].T), np.inf)
    expected = np.lexsort((np.broadcast_to(np.arange(260), key.shape), key))[:, :k]
    near = LM.neighbours(z, k, groups, window)
    np.testing.assert_array_equal(near, expected)
    np.testing.assert_array_equal(LM.neighbours(z, k, groups, window, block=64), near)
    assert LM.mutual_knn(z, z @ rotation(8), k, groups, window) == pytest.approx(1.0)


def test_the_knn_chance_counts_the_candidate_windows():
    """Group 0: the window a (rows 0 and 1) and b. Group 1: c. Group 2: the window d (rows 4 and 5). A row of group 0
    has the 2 windows c and d as candidates, a row of group 1 or 2 has 3 windows."""
    groups, identity = np.array([0, 0, 0, 1, 2, 2]), np.array(["a", "a", "b", "c", "d", "d"])
    assert LM.knn_chance(groups, 2, identity) == pytest.approx(np.mean(2 / np.array([2, 2, 2, 3, 3, 3])))
    # 100 windows, each one in 2 copies in one group of 2 windows: the chance of independent latents.
    identity, groups = np.repeat(np.arange(100), 2), np.repeat(np.arange(50), 4)
    values = [LM.mutual_knn(gaussian(100, 12, seed=s)[identity], gaussian(100, 12, seed=s + 50)[identity], 10, groups,
                            identity) for s in range(10)]
    assert LM.knn_chance(groups, 10, identity) == pytest.approx(10 / 98)
    assert np.mean(values) == pytest.approx(10 / 98, abs=0.01)


# ----------------------------------------------------------------------------- the map from one latent to the other

def test_procrustes_recovers_a_known_rotation():
    source, q = gaussian(2000, 16), rotation(16)
    target = source @ q
    fit = np.arange(2000) < 1600
    found = LM.procrustes(source[fit], target[fit])
    np.testing.assert_allclose(found, q, atol=1e-8)
    scores = LM.map_scores(source[~fit] @ found, target[~fit])
    assert scores["r2"] == pytest.approx(1.0, abs=1e-8)
    assert scores["cosine"] == pytest.approx(1.0, abs=1e-8)
    assert scores["top1"] == 1.0


def test_procrustes_on_shuffled_pairs_explains_nothing():
    """A rotation keeps the variance of its input. With no relation to the target, the residual holds the variance of
    the prediction and of the target: R^2 = 1 - 2 = -1 for centered latents. Ridge on shuffled pairs gives the mean,
    and R^2 near 0."""
    source, q = gaussian(4000, 8), rotation(8)
    target = source @ q
    fit = np.arange(4000) < 3200
    shuffled = np.random.default_rng(0).permutation(3200)
    found = LM.procrustes(source[fit], target[fit][shuffled])
    scores = LM.map_scores(source[~fit] @ found, target[~fit])
    assert scores["r2"] < 0.05
    assert scores["r2"] == pytest.approx(-1.0, abs=0.3)
    assert abs(scores["cosine"]) < 0.3
    assert scores["top1"] < 0.05


def test_the_top1_retrieval_gives_one_identity_to_copies():
    """Rows 0 and 3 are copies. The prediction of row 3 finds row 0 first: right when both have one identity."""
    target = gaussian(6, 4)
    target[3] = target[0]
    assert LM.map_scores(target.copy(), target)["top1"] == pytest.approx(5 / 6)
    identity = np.array(["w0", "w1", "w2", "w0", "w4", "w5"])
    assert LM.map_scores(target.copy(), target, identity)["top1"] == 1.0


def test_the_r2_reads_the_variance_of_the_target_around_its_mean():
    """The mean of the target as the prediction of each row explains nothing: R^2 = 0, also for a target far from 0."""
    target = gaussian(50, 3) + 5.0
    assert LM.map_scores(np.tile(target.mean(axis=0), (50, 1)), target)["r2"] == pytest.approx(0.0, abs=1e-12)


def test_the_group_split_keeps_each_group_on_one_side():
    groups = np.repeat([f"s{i}" for i in range(50)], np.arange(50) % 4 + 1)
    fit, test = LM.group_split(groups, 0.2, seed=3)
    assert not set(groups[fit]) & set(groups[test])
    assert np.all(fit ^ test)
    assert 0.2 <= test.mean() <= 0.2 + 4 / len(groups)
    again = LM.group_split(groups, 0.2, seed=3)
    np.testing.assert_array_equal(again[1], test)
    assert not np.array_equal(LM.group_split(groups, 0.2, seed=4)[1], test)


def test_the_rotation_fit_pads_the_narrow_latent_and_gives_the_references():
    """The source has 2 zero columns, and the target is a rotation of the other 4: the zero padding of the target to 6
    columns makes it a rotation of the source. Then a source with 2 more columns of noise needs more than a rotation."""
    base = gaussian(1500, 4)
    groups = np.repeat(np.arange(500), 3)
    out = LM.rotation_fit(LM.zero_pad(base, 6), base @ rotation(4), groups, "sphere", seed=0)
    assert set(out) == {"procrustes", "ridge", "null", "ridge_alpha"}
    assert set(out["procrustes"]) == {"r2", "cosine", "top1"}
    assert out["procrustes"]["r2"] == pytest.approx(1.0, abs=1e-8)
    assert out["procrustes"]["top1"] == 1.0
    assert out["ridge_alpha"] in LM.RIDGE_ALPHAS
    source = gaussian(1500, 6)
    target = source @ rotation(6)
    wide = LM.rotation_fit(np.hstack([source, gaussian(1500, 2, seed=4)]), target, groups, "centered", seed=0)
    assert 0.5 < wide["procrustes"]["r2"] < 1.0
    assert wide["ridge"]["r2"] > wide["procrustes"]["r2"]
    assert wide["null"]["r2"] < 0.05
    assert wide["null"]["top1"] < 0.05


def test_the_ridge_alpha_comes_from_folds_by_series():
    """Each series holds 4 near copies of one row, and the target has no relation to the source. Leave-one-row-out
    finds the other copies of a row in the fit: it selects a small alpha. Folds by series select a large alpha."""
    groups = np.repeat(np.arange(60), 4)
    source = gaussian(60, 64)[groups] + 0.01 * gaussian(240, 64, seed=2)
    target = gaussian(60, 64, seed=3)[groups] + 0.01 * gaussian(240, 64, seed=4)
    fit, _ = LM.group_split(groups, 0.2, seed=0)
    a, b = LM.unit_sphere(source), LM.unit_sphere(target)
    assert RidgeCV(alphas=LM.RIDGE_ALPHAS).fit(a[fit], b[fit]).alpha_ <= 1e-2
    assert LM.rotation_fit(source, target, groups, "sphere", seed=0)["ridge_alpha"] >= 10.0


def ridge_by_hand(a, b, train, held):
    """[len(RIDGE_ALPHAS)]: the mean squared error on the rows ``held`` of the ridge map with an offset from a to b, fit
    on the rows ``train``. The closed form that Ridge solves: W = (X^T X + alpha I)^-1 X^T Y, with X and Y the fit rows
    minus their means. A prediction is (x - the mean of X) W + the mean of Y. It gives the errors of Ridge to 1e-15."""
    x0, y0 = a[train].mean(axis=0), b[train].mean(axis=0)
    x, y = a[train] - x0, b[train] - y0
    return [np.mean(((a[held] - x0) @ np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y) + y0 - b[held])
                    ** 2) for alpha in LM.RIDGE_ALPHAS]


def search_by_hand(source, target, groups, mean_rows=None):
    """[len(RIDGE_ALPHAS)]: the mean of ridge_by_hand over the GroupKFold folds of the groups, the source wider than the
    target. Each fold subtracts the mean of the rows ``mean_rows`` (by default its fit rows), then puts the rows on the
    unit sphere."""
    errors = []
    for train, held in GroupKFold(LM.SEARCH_FOLDS).split(source, groups=groups):
        rows = train if mean_rows is None else mean_rows
        a = LM.unit_sphere(source - source[rows].mean(axis=0))
        b = LM.zero_pad(LM.unit_sphere(target - target[rows].mean(axis=0)), source.shape[1])
        errors.append(ridge_by_hand(a, b, train, held))
    return np.mean(errors, axis=0)


@pytest.fixture(scope="module")
def offsets():
    """(source, target, groups, out): 30 series of 4 rows, with an offset for each series and an offset of 2 for all
    the rows. The target reads 4 of the 6 columns of the source. out: rotation_fit with the centered normalization."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 4)
    source = 3.0 * rng.normal(size=(30, 6))[groups] + rng.normal(size=(120, 6)) + 2.0   # an offset for each series
    target = source[:, :4] @ rng.normal(size=(4, 4)) + rng.normal(size=(120, 4))
    return source, target, groups, LM.rotation_fit(source, target, groups, "centered", seed=0)


def test_the_ridge_search_centers_each_fold_with_the_mean_of_its_fit_rows(offsets):
    """The centered normalization of a fold of the alpha search reads the mean of the fit rows of that fold. With the
    mean of all the rows, the held-out rows move the centroid: the errors are not the same. rotation_fit takes the alpha
    of the smallest error on its fit rows. The expected errors come from the closed form (search_by_hand)."""
    source, target, groups, out = offsets
    found = LM.ridge_errors(source, target, groups, "centered")
    np.testing.assert_allclose(found, search_by_hand(source, target, groups), rtol=1e-10)
    assert not np.allclose(found, search_by_hand(source, target, groups, np.arange(120)), rtol=1e-3)
    fit, _ = LM.group_split(groups, 0.2, seed=0)
    best = LM.RIDGE_ALPHAS[np.argmin(search_by_hand(source[fit], target[fit], groups[fit]))]
    assert out["ridge_alpha"] == best


def test_the_rotation_fit_centers_with_the_mean_of_its_fit_rows():
    """The centered normalization of rotation_fit reads the mean of the fit rows of group_split: the held-out rows do
    not move the centroid. 100 series of 3 rows, not the 30 series of the fixture offsets: each series holds 0.01 of
    the rows. The share 0.2 holds out 20 series, and a share of 0.19 holds out 19 series: the fit rows and their mean
    change. With the 30 series of offsets, each share from 0.17 to 0.2 holds out the same 6 series."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 3)
    source = 3.0 * rng.normal(size=(100, 6))[groups] + rng.normal(size=(300, 6)) + 2.0
    target = source @ rotation(6) + rng.normal(size=(300, 6))
    fit, test = LM.group_split(groups, 0.2, seed=0)
    a, b = LM.prepare(source, target, fit, "centered")
    expected = LM.map_scores(a[test] @ LM.procrustes(a[fit], b[fit]), b[test])
    found = LM.rotation_fit(source, target, groups, "centered", seed=0)["procrustes"]
    assert found == pytest.approx(expected, rel=1e-10)


def test_the_ridge_is_a_linear_reference_that_can_score_lower_than_the_rotation():
    """A rotation with much noise. Ridge makes its predictions shorter, which gives a smaller squared error (R^2). Its
    direction is less exact than the direction of the rotation: a lower mean cosine and top-1. Thus ridge is the linear
    reference, not an upper reference."""
    rng = np.random.default_rng(0)
    source = rng.normal(size=(900, 32))
    target = source @ rotation(32, seed=100) + 1.5 * rng.normal(size=(900, 32))
    out = LM.rotation_fit(source, target, np.arange(900), "sphere", seed=0)
    assert out["ridge"]["r2"] > out["procrustes"]["r2"] + 0.1
    assert out["ridge"]["cosine"] < out["procrustes"]["cosine"]
    assert out["ridge"]["top1"] < out["procrustes"]["top1"]
    assert "upper" not in LM.__doc__ + LM.rotation_fit.__doc__


def test_the_rotation_fit_reads_the_identity_of_the_windows():
    """Each window is in 2 series. The prediction of a copy finds the first copy: right only with the identity."""
    source = gaussian(300, 4)[np.tile(np.arange(300), 2)]
    identity = np.tile(np.arange(300), 2)
    target = source @ rotation(4)
    groups = np.arange(600)
    assert LM.rotation_fit(source, target, groups, "sphere", identity=identity)["procrustes"]["top1"] == 1.0
    assert LM.rotation_fit(source, target, groups, "sphere")["procrustes"]["top1"] < 1.0


# ----------------------------------------------------------------------------- the probes

def classes(n_groups=60, rows=4, d=8, separation=4.0, seed=0):
    """(z, labels, groups): 3 classes with different means. The rows of a group have the class of the group."""
    rng = np.random.default_rng(seed)
    group_class = np.arange(n_groups) % 3
    labels = np.repeat(np.array(["a", "b", "c"])[group_class], rows)
    groups = np.repeat(np.arange(n_groups), rows)
    means = rng.normal(size=(3, d)) * separation
    return means[np.repeat(group_class, rows)] + rng.normal(size=(n_groups * rows, d)), labels, groups


@pytest.mark.group("separable")
def test_the_half_split_keeps_each_series_on_one_side_and_each_class_on_both():
    z, labels, groups = classes(n_groups=30)
    fit, test = LM.half_split(labels, groups, seed=0)
    assert not set(groups[fit]) & set(groups[test])
    assert sorted(np.concatenate([fit, test])) == list(range(len(z)))
    for c in "abc":
        assert c in set(labels[fit]) and c in set(labels[test])
    np.testing.assert_array_equal(LM.half_split(labels, groups, seed=0)[1], test)


@pytest.fixture(scope="module")
def wrong_series():
    """(labels, pred, groups, interval): 100 series of 4 rows, of the classes 0 and 1 in turn. 30 % of the series get
    the wrong class on all their rows. interval: accuracy_interval of 200 draws of the series, the seed 0. All the rows
    of a series have one prediction: the draws and their values do not depend on the count of rows of a series. The
    classes are numbers: balanced_accuracy_score reads numbers faster than text, and gives the same values."""
    labels = np.repeat(np.arange(100) % 2, 4)
    groups = np.repeat(np.arange(100), 4)
    wrong = np.repeat(np.random.default_rng(0).random(100) < 0.3, 4)
    pred = np.where(wrong, 1 - labels, labels)
    return labels, pred, groups, LM.accuracy_interval(labels, pred, groups, draws=200, seed=0)


@pytest.mark.group("intervals")
def test_the_accuracy_interval_holds_the_accuracy_of_all_the_series(wrong_series):
    """All the predictions right: each draw gives the accuracy 1, thus 10 draws give (1, 1) as 50 draws do."""
    labels, pred, groups, (low, high) = wrong_series
    np.testing.assert_array_equal(LM.accuracy_interval(labels, labels.copy(), groups, draws=10), (1.0, 1.0))
    assert low < LM.balanced_accuracy_score(labels, pred) < high and high - low < 0.3


@pytest.mark.group("intervals")
def test_the_accuracy_interval_draws_whole_series_and_reads_its_level(wrong_series):
    """Each series holds 4 rows with one prediction, right or wrong. A draw of the rows takes the 4 rows as independent:
    its interval is about 2 times too narrow. The interval of the level 0.5 is inside the interval of 0.95 of the same
    draws. Both levels read the percentiles of one list of draws, thus 20 draws are sufficient for this check."""
    labels, pred, groups, (low, high) = wrong_series
    row_low, row_high = LM.accuracy_interval(labels, pred, np.arange(400), draws=200, seed=0)
    assert high - low > 1.5 * (row_high - row_low)
    wide_low, wide_high = LM.accuracy_interval(labels, pred, groups, draws=20, seed=0)
    narrow_low, narrow_high = LM.accuracy_interval(labels, pred, groups, draws=20, seed=0, level=0.5)
    assert wide_low < narrow_low < narrow_high < wide_high


@pytest.mark.group("separable")
def test_the_probe_split_holds_each_class_on_both_sides_of_each_fold_of_the_search():
    z, labels, groups = classes()
    fit, test, splits, dropped = LM.probe_split(labels, groups, groups, seed=0)
    assert dropped == [] and not set(groups[fit]) & set(groups[test])
    assert len(splits) == LM.SEARCH_FOLDS
    for train, held in splits:
        assert set(labels[fit][train]) == set(labels[fit][held]) == {"a", "b", "c"}
        assert not set(groups[fit][train]) & set(groups[fit][held])


@pytest.fixture(scope="module")
def separable():
    """(labels, groups, out, parts) of classes(): 3 classes far apart. out: the scores of all the probes. parts: the
    scores of the same data in 2 more calls with names, ("logistic", "lda") and the 3 other probes. Each probe finds all
    the classes (accuracy 1), thus each draw of an interval gives 1: 1 draw gives the interval of 200 draws, (1, 1)."""
    z, labels, groups = classes()
    out = LM.probe_scores(z, labels, groups, seed=0, k=5, draws=1)
    parts = [LM.probe_scores(z, labels, groups, seed=0, k=5, draws=1, names=names)
             for names in (("logistic", "lda"), ("linear_svm", "rbf_svm", "knn"))]
    return labels, groups, out, parts


@pytest.mark.group("separable")
def test_the_probes_find_separable_classes(separable):
    """The 2 calls with names give the scores of each probe again: the same inputs give the same scores."""
    labels, groups, out, parts = separable
    assert set(out["probes"]) == set(LM.PROBES)
    for name, probe in out["probes"].items():
        assert probe["accuracy"] > 0.95, name
        assert probe["low"] <= probe["accuracy"] <= probe["high"]
    assert out["probes"]["rbf_svm"]["C"] in LM.RBF_C_GRID and out["probes"]["logistic"]["C"] in LM.C_GRID
    assert out["probes"]["knn"]["C"] is None and out["probes"]["knn"]["C_at_edge"] is None
    assert out["probes"]["lda"]["convergence_warnings"] == 0 and out["probes"]["lda"]["fits"] == 1
    assert out["probes"]["rbf_svm"]["fits"] == len(LM.RBF_C_GRID) * LM.SEARCH_FOLDS + 1
    assert out["chance"] == pytest.approx(1 / 3)
    assert out["classes"] == 3 and out["dropped"] == [] and out["windows"] == len(LM.half_split(labels, groups)[1])
    assert sorted(name for part in parts for name in part["probes"]) == sorted(LM.PROBES)
    for part in parts:
        assert part == {**out, "probes": {name: out["probes"][name] for name in part["probes"]}}


@pytest.mark.group("separable")
def test_the_rbf_svm_searches_c_up_to_1000():
    """The RBF SVM selected C = 10, the top of C_GRID, on 3 labels of #525."""
    assert max(LM.RBF_C_GRID) == 1000.0 and 100.0 in LM.RBF_C_GRID and set(LM.C_GRID) < set(LM.RBF_C_GRID)


class OnlyAtC1(ClassifierMixin, BaseEstimator):
    """A test classifier: the class of the nearest class mean when C is 1, else the first class for all the rows."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.classes_, inverse = np.unique(y, return_inverse=True)
        self.means_ = np.array([X[inverse == i].mean(axis=0) for i in range(len(self.classes_))])
        return self

    def predict(self, X):
        nearest = np.argmin(((X[:, None] - self.means_[None]) ** 2).sum(axis=-1), axis=1)
        return self.classes_[nearest if self.C == 1.0 else np.zeros(len(X), dtype=int)]


@pytest.mark.group("datasets")
def test_the_probes_say_whether_c_is_at_an_edge_of_its_grid(monkeypatch):
    """Only C = 1 separates the classes: the search selects it, at the top, inside or at the bottom of the grid."""
    z, labels, groups = classes()
    grids = {"top": (0.5, 1.0), "inside": (0.5, 1.0, 2.0), "bottom": (1.0, 2.0)}
    monkeypatch.setattr(LM, "PROBES", {name: (lambda k: OnlyAtC1(), grid) for name, grid in grids.items()})
    out = LM.probe_scores(z, labels, groups, seed=0, draws=1)["probes"]
    assert {name: (p["C"], p["C_at_edge"]) for name, p in out.items()} == {
        "top": (1.0, True), "inside": (1.0, False), "bottom": (1.0, True)}


@pytest.mark.group("datasets")
def test_the_probes_count_the_convergence_warnings(monkeypatch):
    """A linear SVM of one iteration warns at each fit: each C of the search on each fold, then the final fit."""
    grid = (0.1, 1.0)
    monkeypatch.setattr(LM, "PROBES", {"linear_svm": (lambda k: LinearSVC(max_iter=1), grid)})
    z, labels, groups = classes()
    probe = LM.probe_scores(z, labels, groups, seed=0, draws=1)["probes"]["linear_svm"]
    assert probe["fits"] == len(grid) * LM.SEARCH_FOLDS + 1
    assert probe["convergence_warnings"] == probe["fits"]


class WarnsAtFit(OnlyAtC1):
    """A test classifier: OnlyAtC1 with a UserWarning at each fit."""

    def fit(self, X, y):
        warnings.warn("a warning of the fit", UserWarning)
        return super().fit(X, y)


@pytest.mark.group("datasets")
def test_the_probes_let_the_other_warnings_go_out(monkeypatch):
    """The probes count the ConvergenceWarnings and keep them. The other warnings go out as usual."""
    monkeypatch.setattr(LM, "PROBES", {"warns": (lambda k: WarnsAtFit(), (1.0,))})
    z, labels, groups = classes()
    with pytest.warns(UserWarning, match="a warning of the fit"):
        probe = LM.probe_scores(z, labels, groups, seed=0, draws=1)["probes"]["warns"]
    assert probe["convergence_warnings"] == 0


@pytest.fixture(scope="module")
def scaled():
    """(out, test): the scores of all the probes on the columns of 2 scales. 2 columns give the class, at a scale of
    0.001, and 2 columns of noise have a scale of 1000. classes(n_groups=18) has 18 series of 4 rows, 6 of each class,
    and the half split holds 3 series of each class on each side: 9 series of 4 rows, 36 rows. 3 series of a class in
    the fit half are as many as the SEARCH_FOLDS folds of the C search: each fold holds out 1 series of the class, and
    the class stays. k = 1000 neighbours: the kNN, the only probe that reads k, takes all the 36 rows of the fit half.
    test: the rows of the other half."""
    z, labels, groups = classes(n_groups=18, d=2, separation=6.0)
    scaled = np.hstack([0.001 * z, 1000.0 * np.random.default_rng(1).normal(size=(len(z), 2))])
    return LM.probe_scores(scaled, labels, groups, seed=0, k=1000, draws=1), LM.half_split(labels, groups)[1]


@pytest.mark.group("random")
def test_the_probes_read_standardized_columns(scaled):
    """The probes that read the standardized columns find the classes."""
    out = scaled[0]["probes"]
    for name in ("lda", "logistic", "linear_svm", "rbf_svm"):
        assert out[name]["accuracy"] > 0.9, name


@pytest.mark.group("separable")
def test_the_probes_fit_only_the_classifiers_that_names_gives(separable):
    """parts[0] of the fixture separable: the call with the names ("logistic", "lda")."""
    _, _, out, parts = separable
    assert list(parts[0]["probes"]) == ["logistic", "lda"]
    assert parts[0]["probes"]["lda"] == out["probes"]["lda"]


@pytest.mark.group("random")
def test_the_knn_probe_takes_at_most_the_rows_of_the_fit_half(scaled):
    """The fit half holds 36 rows, fewer than the k = 1000 neighbours: all the probes give their scores. It holds 3
    series of each class, as many as the folds of the C search, thus the 3 classes stay. The data before #534 (12
    series of 1 row, 2 classes) also held 3 series of each class in the fit half."""
    out, test = scaled
    assert set(out["probes"]) == set(LM.PROBES) and out["windows"] == len(test) == 36
    assert out["classes"] == 3 and out["dropped"] == []


@pytest.mark.group("random")
def test_the_probes_stay_near_chance_on_random_labels():
    z, labels, groups = classes(n_groups=150, separation=0.0)
    out = LM.probe_scores(z, labels, groups, seed=0, k=5, draws=1)
    for name, probe in out["probes"].items():
        assert abs(probe["accuracy"] - 1 / 3) < 0.12, name


@pytest.mark.group("intervals")
def test_the_lda_view_draws_the_held_out_series_on_2_discriminants():
    z, labels, groups = classes(n_groups=120)
    test, points, accuracy, dropped = LM.lda_view(z, labels, groups, seed=0)
    assert points.shape == (len(test), 2) and dropped == []
    np.testing.assert_array_equal(test, LM.half_split(labels, groups, seed=0)[1])   # the split of the probes
    assert accuracy > 0.95
    two = labels != "c"
    test, points, _, _ = LM.lda_view(z[two], labels[two], groups[two], seed=0)
    assert points.shape == (len(test), 1)   # 2 classes give 1 discriminant


@pytest.mark.group("intervals")
@pytest.mark.parametrize("seed", [0, 1])
def test_the_lda_view_drops_the_classes_that_a_half_misses(seed):
    """The class "alone" has one series: one half of the split misses it. On the test half, a class that the fit
    missed has a recall of 0. A class that the test missed makes balanced_accuracy_score warn. The view drops the
    class, as probe_split does, and says so."""
    z, labels, groups = classes(n_groups=120)
    labels = labels.astype(object)
    labels[:4], groups[:4] = "alone", -1
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        test, points, accuracy, dropped = LM.lda_view(z, labels, groups, seed=seed)
    assert dropped == ["alone"] and "alone" not in set(labels[test]) and accuracy > 0.95
    fit, held = LM.half_split(labels, groups, seed=seed)
    np.testing.assert_array_equal(test, held[labels[held] != "alone"])
    assert points.shape == (len(test), 2)
    with pytest.raises(LM.TooFewClasses, match="alone"):
        keep = (labels == "a") | (labels == "alone")
        LM.lda_view(z[keep], labels[keep], groups[keep], seed=seed)


@pytest.mark.group("separable")
def test_the_probes_drop_a_class_of_one_series():
    """A split by series puts the series of a class of one series on one half only."""
    z, labels, groups = classes()
    labels = labels.astype(object)
    labels[:4], groups[:4] = "alone", -1
    out = LM.probe_scores(z, labels, groups, seed=0, k=5, draws=1)
    assert out["dropped"] == ["alone"] and out["classes"] == 3


@pytest.mark.group("separable")
def test_the_probes_drop_a_class_that_a_fold_of_the_search_misses():
    """A class of 3 series has at most 2 series in the fit half: one of the 3 folds of the search misses it."""
    z, labels, groups = classes()
    labels = labels.astype(object)
    labels[:12], groups[:12] = "few", np.repeat([-1, -2, -3], 4)
    out = LM.probe_scores(z, labels, groups, seed=0, k=5, draws=1)
    assert out["dropped"] == ["few"] and out["classes"] == 3


@pytest.mark.group("separable")
def test_the_probes_need_2_classes_that_stay():
    """The class c has 2 series: it leaves, and one class stays."""
    z, labels, groups = classes()
    keep = (labels != "c") | (groups < 6)
    two = labels[keep] != "b"
    with pytest.raises(LM.TooFewClasses, match="c"):
        LM.probe_scores(z[keep][two], labels[keep][two], groups[keep][two], seed=0)


def datasets(n=60, series=6, rows=2, d=8, seed=0):
    """(z, domain, dataset, series): each dataset has its own random mean, and its domain is its number modulo 3. Thus
    only the dataset gives the domain: no direction of the latent is common to the datasets of a domain."""
    rng = np.random.default_rng(seed)
    dataset = np.repeat(np.arange(n), series * rows)
    domain = np.array(["a", "b", "c"])[dataset % 3]
    z = 3.0 * rng.normal(size=(n, d))[dataset] + rng.normal(size=(len(dataset), d))
    return z, domain, dataset, np.repeat(np.arange(n * series), rows)


@pytest.mark.group("datasets")
def test_the_probes_on_held_out_datasets_do_not_read_the_dataset():
    """By series, the kNN and the RBF SVM find the domain of the dataset of each held-out series. By dataset, the
    held-out datasets are new: the probes stay near chance (1/3). The C search holds out series of the fit datasets.
    The test reads only the scores of the kNN and the RBF SVM (names). It reads the halves and the folds on 12
    datasets, 4 of each domain: each fit dataset keeps its 6 series, as with 60 datasets."""
    z, domain, dataset, series = datasets()
    names = ("knn", "rbf_svm")
    by_series = LM.probe_scores(z, domain, series, seed=0, k=5, draws=1, names=names)["probes"]
    by_dataset = LM.probe_scores(z, domain, dataset, seed=0, k=5, draws=1, search_groups=series, names=names)["probes"]
    for name in names:
        assert by_series[name]["accuracy"] > 0.8 and by_dataset[name]["accuracy"] < 0.6, name
    _, domain, dataset, series = datasets(n=12)
    fit, test, splits, _ = LM.probe_split(domain, dataset, series, seed=0)
    assert not set(dataset[fit]) & set(dataset[test])
    assert any(set(dataset[fit][train]) & set(dataset[fit][held]) for train, held in splits)   # folds by series


@pytest.mark.group("datasets")
def test_the_probes_take_the_halves_of_the_split_function():
    """probe_split and probe_scores read the halves of ``split``, here random_half_split on held-out datasets. 12
    datasets, 4 of each domain: the split holds out 2 datasets of each domain, and the fit half keeps 12 series of each
    domain for the search."""
    z, domain, dataset, series = datasets(n=12)
    for seed in range(3):
        fit, test = LM.random_half_split(domain, dataset, seed)
        split_fit, split_test, splits, dropped = LM.probe_split(domain, dataset, series, seed, LM.random_half_split)
        assert dropped == [] and len(splits) == LM.SEARCH_FOLDS
        np.testing.assert_array_equal(split_fit, fit), np.testing.assert_array_equal(split_test, test)
    out = LM.probe_scores(z, domain, dataset, seed=1, k=5, draws=1, search_groups=series, split=LM.random_half_split)
    assert out["windows"] == len(LM.random_half_split(domain, dataset, 1)[1]) and out["classes"] == 3


@pytest.mark.group("datasets")
def test_the_c_search_folds_by_the_search_groups():
    """12 datasets, 4 for each domain: the fit half holds 2 datasets of each domain, fewer than the 3 folds of the
    search. The search groups, the series, give each domain 12 series in the fit half."""
    z, domain, dataset, series = datasets(n=12)
    out = LM.probe_scores(z, domain, dataset, seed=0, k=5, draws=1, search_groups=series)
    assert out["classes"] == 3 and out["dropped"] == []
    with pytest.raises(LM.TooFewClasses):
        LM.probe_scores(z, domain, dataset, seed=0, k=5)
