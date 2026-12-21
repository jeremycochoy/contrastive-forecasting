"""The measures of latent_metrics.py on data with a known answer: the quality of one latent, the likeness of 2 latents,
and the map from one latent to the other."""
import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_the_cka_interval_is_centered_on_the_value_and_gives_the_spread_of_other_samples():
    """The interval of one sample against the CKA of 100 other samples of the same law."""
    x, y = sample(400, 0)
    value = LM.linear_cka(x, y)
    low, high = LM.cka_interval(x, y, draws=200, seed=0)
    assert (low + high) / 2 == pytest.approx(value)
    spread = np.std([LM.linear_cka(*sample(400, seed)) for seed in range(1, 101)])
    assert 0.5 < (high - low) / (2 * 1.96 * spread) < 2.0
    assert LM.cka_interval(x, y, draws=200, seed=0) == (low, high)


def test_the_cka_map_gives_the_cka_of_each_pair_of_layers():
    xs = [gaussian(100, 4, seed=s) for s in range(3)]
    ys = [xs[1] @ rotation(4), gaussian(100, 5, seed=9)]
    out = LM.cka_map(xs, ys)
    assert out.shape == (3, 2)
    assert out[1, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(LM.linear_cka(xs[0], ys[1]))


def test_the_mutual_knn_alignment_is_1_for_a_rotation_and_at_chance_for_independent_latents():
    x = gaussian(600, 12)
    assert LM.mutual_knn(x, x @ rotation(12), k=10) == pytest.approx(1.0)
    chance = 10 / 599
    assert LM.mutual_knn(x, gaussian(600, 12, seed=7), k=10) == pytest.approx(chance, abs=0.02)
    # The rows go in blocks: the blocks give the same neighbours.
    assert LM.mutual_knn(x, x @ rotation(12), k=10, block=64) == pytest.approx(1.0)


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
    assert set(out) == {"procrustes", "ridge", "null"}
    assert set(out["procrustes"]) == {"r2", "cosine", "top1"}
    assert out["procrustes"]["r2"] == pytest.approx(1.0, abs=1e-8)
    assert out["procrustes"]["top1"] == 1.0
    source = gaussian(1500, 6)
    target = source @ rotation(6)
    wide = LM.rotation_fit(np.hstack([source, gaussian(1500, 2, seed=4)]), target, groups, "centered", seed=0)
    assert 0.5 < wide["procrustes"]["r2"] < 1.0
    assert wide["ridge"]["r2"] > wide["procrustes"]["r2"]
    assert wide["null"]["r2"] < 0.05
    assert wide["null"]["top1"] < 0.05


# ----------------------------------------------------------------------------- the probes

def classes(n_groups=60, rows=4, d=8, separation=4.0, seed=0):
    """(z, labels, groups): 3 classes with different means. The rows of a group have the class of the group."""
    rng = np.random.default_rng(seed)
    group_class = np.arange(n_groups) % 3
    labels = np.repeat(np.array(["a", "b", "c"])[group_class], rows)
    groups = np.repeat(np.arange(n_groups), rows)
    means = rng.normal(size=(3, d)) * separation
    return means[np.repeat(group_class, rows)] + rng.normal(size=(n_groups * rows, d)), labels, groups


def test_the_half_split_keeps_each_series_on_one_side_and_each_class_on_both():
    z, labels, groups = classes(n_groups=30)
    fit, test = LM.half_split(labels, groups, seed=0)
    assert not set(groups[fit]) & set(groups[test])
    assert sorted(np.concatenate([fit, test])) == list(range(len(z)))
    for c in "abc":
        assert c in set(labels[fit]) and c in set(labels[test])
    np.testing.assert_array_equal(LM.half_split(labels, groups, seed=0)[1], test)


def test_the_accuracy_interval_holds_the_accuracy_of_all_the_series():
    labels = np.repeat(np.array(["a", "b"] * 50), 3)
    groups = np.repeat(np.arange(100), 3)
    pred = labels.copy()
    np.testing.assert_array_equal(LM.accuracy_interval(labels, pred, groups, draws=50), (1.0, 1.0))
    wrong = np.random.default_rng(0).random(100) < 0.3   # 30 % of the series get the wrong class
    pred[np.repeat(wrong, 3)] = np.where(labels[np.repeat(wrong, 3)] == "a", "b", "a")
    low, high = LM.accuracy_interval(labels, pred, groups, draws=200)
    assert low < LM.balanced_accuracy_score(labels, pred) < high and high - low < 0.3


def test_the_probes_find_separable_classes():
    z, labels, groups = classes()
    out = LM.probe_scores(z, labels, groups, seed=0, k=5)
    assert set(out["probes"]) == set(LM.PROBES)
    for name, probe in out["probes"].items():
        assert probe["accuracy"] > 0.95, name
        assert probe["low"] <= probe["accuracy"] <= probe["high"]
    assert out["probes"]["rbf_svm"]["C"] in LM.C_GRID and out["probes"]["knn"]["C"] is None
    assert out["chance"] == pytest.approx(1 / 3)
    assert out["classes"] == 3 and out["dropped"] == [] and out["windows"] == len(LM.half_split(labels, groups)[1])
    assert LM.probe_scores(z, labels, groups, seed=0, k=5, jobs=2) == out   # the C search in 2 processes


def test_the_probes_stay_near_chance_on_random_labels():
    z, labels, groups = classes(n_groups=150, separation=0.0)
    out = LM.probe_scores(z, labels, groups, seed=0, k=5)
    for name, probe in out["probes"].items():
        assert abs(probe["accuracy"] - 1 / 3) < 0.12, name


def test_the_lda_view_draws_the_held_out_series_on_2_discriminants():
    z, labels, groups = classes(n_groups=120)
    test, points, accuracy = LM.lda_view(z, labels, groups, seed=0)
    assert points.shape == (len(test), 2)
    np.testing.assert_array_equal(test, LM.half_split(labels, groups, seed=0)[1])   # the split of the probes
    assert accuracy > 0.95
    two = labels != "c"
    test, points, _ = LM.lda_view(z[two], labels[two], groups[two], seed=0)
    assert points.shape == (len(test), 1)   # 2 classes give 1 discriminant


def test_the_probes_drop_a_class_of_one_series():
    """A class with one series cannot be held out by series."""
    z, labels, groups = classes()
    labels, groups = labels.astype(object), groups.astype(object)
    labels[:4], groups[:4] = "alone", "only one"
    out = LM.probe_scores(z, labels, groups, seed=0, k=5)
    assert out["dropped"] == ["alone"] and out["classes"] == 3
