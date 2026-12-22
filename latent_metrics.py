"""The measures of a latent space, and of the likeness of 2 latent spaces (issue #525).

A latent is a matrix [n, d]: one row for each window. 2 latents of the same windows have the same rows. The windows of
a series are not independent: the splits, the bootstrap draws and the neighbours read groups of rows (linked_groups).

- The quality of one latent: the eigenvalues of its covariance (dimensional collapse, Jing and others 2022), its
  effective rank RankMe (Garrido and others 2023), and the balanced accuracy of 5 probes on held-out groups
  (probe_scores): LDA, a logistic regression, a linear SVM, an RBF SVM and a kNN. lda_view gives a supervised 2D view
  of the held-out series.
- The likeness of 2 latents: linear CKA (Kornblith and others 2019) with a bootstrap interval over the series, and the
  mutual kNN alignment (Huh and others 2024) over distinct windows, without the windows of the same series.
- The map from one latent to the other (rotation_fit): an orthogonal Procrustes fit, a ridge fit (the linear
  reference), and the Procrustes fit on shuffled pairs (the null).
"""
import warnings
from statistics import NormalDist

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

NORMALIZATIONS = ("sphere", "centered")   # normalize: the unit sphere as the card says, or after the mean
RANKME_EPS = 1e-7                         # the epsilon of RankMe (Garrido and others 2023)
RIDGE_ALPHAS = np.logspace(-4, 4, 17)     # the alphas of the ridge map: a search by groups selects one (ridge_errors)


# ----------------------------------------------------------------------------- the normalizations

def unit_sphere(z):
    """z with each row at the norm 1. A row of zeros stays zeros."""
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(norms > 0, norms, 1.0)


def zero_pad(z, width):
    """[n, width]: z [n, d] with width - d columns of zeros on the right."""
    if width < z.shape[1]:
        raise ValueError(f"zero_pad: the width {width} is less than the {z.shape[1]} columns of the latent")
    return np.pad(z, ((0, 0), (0, width - z.shape[1])))


def normalize(z, fit, how):
    """z on the unit sphere. ``how`` "sphere": each row as it is. "centered": each row minus the mean of the rows of
    ``fit`` (a bool mask or row indices), then the unit sphere."""
    if how == "sphere":
        return unit_sphere(z)
    if how == "centered":
        return unit_sphere(z - z[fit].mean(axis=0))
    raise ValueError(f"normalize: give one of {NORMALIZATIONS}, not {how!r}")


# ----------------------------------------------------------------------------- the groups of the rows

def linked_groups(*labelings):
    """[n] int: the group of each row. 2 rows that share a value of one of the label arrays ``labelings`` are in one
    group, and so on (the connected components). With the series and the identity of the window, a group holds the
    windows of a series and the copies of these windows in other series."""
    n, starts, ends = len(labelings[0]), [], []
    for values in labelings:
        codes = np.unique(values, return_inverse=True)[1]
        order = np.argsort(codes, kind="stable")
        same = codes[order][1:] == codes[order][:-1]
        starts.append(order[:-1][same])
        ends.append(order[1:][same])
    starts, ends = np.concatenate(starts), np.concatenate(ends)
    return connected_components(coo_matrix((np.ones(len(starts)), (starts, ends)), shape=(n, n)), directed=False)[1]


def stratified_group_folds(labels, groups, folds, seed=0):
    """[(train, test)]: the row indices of ``folds`` folds of the groups, each class spread on the folds as evenly as
    the groups permit (StratifiedGroupKFold). No group has rows on both sides of a fold. The seed sets a random order
    of the groups. StratifiedGroupKFold(shuffle=True) of scikit-learn 1.7.2 shuffles the class counts of the groups
    but not the groups, which breaks the stratification: thus the groups get random codes, and the folds do not
    shuffle."""
    names, inverse = np.unique(groups, return_inverse=True)
    codes = np.random.default_rng(seed).permutation(len(names))[inverse]
    with warnings.catch_warnings():   # a class with fewer rows than folds: the callers drop it
        warnings.simplefilter("ignore", UserWarning)
        return list(StratifiedGroupKFold(folds).split(labels, labels, codes))


def half_split(labels, groups, seed=0):
    """(fit, test): the row indices of 2 halves of the groups (stratified_group_folds, 2 folds). A class of 2 groups or
    more, with one class in each group, has rows on both halves."""
    return stratified_group_folds(labels, groups, 2, seed)[0]


def random_half_split(labels, groups, seed=0):
    """(fit, test): the row indices of 2 halves of the groups, a random half for each class. Each group goes with the
    class of most of its rows. For each class, a random half of its groups, rounded down, goes to the test half: thus
    a class of 2 groups or more has groups on both halves. With groups of one class each, the seed of half_split moves
    only the groups of equal size, because StratifiedGroupKFold sorts the groups by their class counts."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    names, inverse = np.unique(groups, return_inverse=True)
    classes, codes = np.unique(labels, return_inverse=True)
    counts = np.zeros((len(names), len(classes)), dtype=np.int64)
    np.add.at(counts, (inverse, codes), 1)
    major, rng, held = counts.argmax(axis=1), np.random.default_rng(seed), []
    for c in range(len(classes)):
        members = np.flatnonzero(major == c)   # the groups of the class c
        held.extend(rng.permutation(members)[:len(members) // 2])
    test = np.isin(inverse, held)
    return np.flatnonzero(~test), np.flatnonzero(test)


# ----------------------------------------------------------------------------- the quality of one latent

def covariance_spectrum(z):
    """[d]: the eigenvalues of the covariance of the rows of z, the largest first. The float error can give an
    eigenvalue under 0: it becomes 0."""
    return np.clip(np.linalg.eigvalsh(np.cov(z, rowvar=False))[::-1], 0.0, None)


def rankme(z, eps=RANKME_EPS):
    """The effective rank of z (RankMe, Garrido and others 2023): exp of the entropy of its singular values, each
    divided by their sum. As in the paper, the rows are not centered."""
    s = np.linalg.svd(np.asarray(z, dtype=np.float64), compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)   # the values of C of the search of the logistic regression and the linear SVM
RBF_C_GRID = C_GRID + (100.0, 1000.0)    # the RBF SVM selected 10, the top of C_GRID, on 3 labels of #525
SEARCH_FOLDS = 3                          # the folds of the search, by series on the fit half
# The probes of probe_scores: (the classifier for k neighbours, the values of C of its search or None). Each one but
# the kNN reads the standardized columns. The kNN reads the latent as it is, by cosine.
PROBES = {
    "lda": (lambda k: LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"), None),
    "logistic": (lambda k: LogisticRegression(class_weight="balanced", max_iter=5000), C_GRID),
    "linear_svm": (lambda k: LinearSVC(class_weight="balanced", max_iter=20000), C_GRID),
    "rbf_svm": (lambda k: SVC(kernel="rbf", class_weight="balanced"), RBF_C_GRID),
    "knn": (lambda k: KNeighborsClassifier(n_neighbors=k, metric="cosine"), None),
}


def accuracy_interval(labels, pred, groups, draws=200, seed=0, level=0.95):
    """(low, high): the central ``level`` interval of the balanced accuracy of the predictions ``pred`` over draws of
    the groups with replacement (a bootstrap of the series: the windows of a series are not independent). A draw that
    misses a class gives the balanced accuracy of the other classes."""
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    rows_of = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    rng = np.random.default_rng(seed)
    draw = lambda: np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
    with warnings.catch_warnings():   # balanced_accuracy_score warns on a draw that misses a class
        warnings.simplefilter("ignore", UserWarning)
        values = [balanced_accuracy_score(labels[rows], pred[rows]) for rows in (draw() for _ in range(draws))]
    tail = 50.0 * (1.0 - level)
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


class TooFewClasses(ValueError):
    """probe_split keeps fewer than 2 classes."""


def probe_split(labels, groups, search_groups, seed=0, split=half_split):
    """(fit, test, splits, dropped): the rows of the probes and the folds of their C search. fit and test: the halves
    of the groups that ``split`` gives (half_split or random_half_split). splits: the SEARCH_FOLDS folds of the fit
    rows (stratified_group_folds of the search_groups), index pairs into fit. A class leaves fit and test (dropped)
    when a half has none of its rows, when it has fewer than SEARCH_FOLDS search groups in fit, or when a side of a
    fold has none of its rows. Then the folds start again."""
    fit, test = split(labels, groups, seed)
    dropped = set(labels) - (set(labels[fit]) & set(labels[test]))
    while True:
        fit = fit[~np.isin(labels[fit], list(dropped))]
        y, g = labels[fit], search_groups[fit]
        missed = {c for c in set(y) if len(set(g[y == c])) < SEARCH_FOLDS}
        if len(set(y) - missed) < 2:
            raise TooFewClasses(f"fewer than 2 classes stay, dropped: {sorted(map(str, dropped | missed))}")
        if not missed:
            splits = stratified_group_folds(y, g, SEARCH_FOLDS, seed)
            missed = set(y) - set.intersection(*(set(y[train]) & set(y[held]) for train, held in splits))
            if not missed:
                return fit, test[~np.isin(labels[test], list(dropped))], splits, sorted(map(str, dropped))
        dropped |= missed


def probe(estimator, grid, z, labels, splits):
    """(the classifier fit on the rows z, its C or None, the count of its ConvergenceWarnings). ``grid``: the values of
    C of a search by balanced accuracy on the folds ``splits``, or None for no search. The count holds the warnings of
    each fit of this process: each C on each fold, then the final fit. The other warnings go out as usual."""
    model = estimator if isinstance(estimator, KNeighborsClassifier) else make_pipeline(StandardScaler(), estimator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if grid is None:
            model, c = model.fit(z, labels), None
        else:
            step = f"{model.steps[-1][0]}__C"
            search = GridSearchCV(model, {step: list(grid)}, cv=splits, scoring="balanced_accuracy").fit(z, labels)
            model, c = search.best_estimator_, float(search.best_params_[step])
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return model, c, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def probe_scores(z, labels, groups, seed=0, k=10, draws=200, search_groups=None, split=half_split, names=None):
    """{"probes": {name: {"accuracy", "low", "high", "C", "C_at_edge", "convergence_warnings", "fits"}}, "chance",
    "classes", "dropped", "windows"}: the balanced accuracy of the classifiers of PROBES on the windows of held-out
    groups. ``names``: the classifiers to fit, in their order, by default all of PROBES. ``groups``: the series, or the
    datasets for a score on held-out datasets. Each classifier fits the windows of half of the groups (probe_split with
    ``split``, and half_split is also the split of lda_view) and predicts the windows of the other half. The logistic
    regression and the SVMs weight the classes for a balanced fit. low and high: accuracy_interval over the groups.
    ``search_groups``: the groups of the folds of the C search, by default ``groups``. C_at_edge: C is the smallest or
    the largest value of its grid. convergence_warnings: the ConvergenceWarnings of the ``fits`` fits of the classifier
    (probe). With fewer than 2 classes left (probe_split), it raises TooFewClasses."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    search_groups = groups if search_groups is None else np.asarray(search_groups)
    fit, test, splits, dropped = probe_split(labels, groups, search_groups, seed, split)
    classes = len(np.unique(labels[fit]))
    out = {"probes": {}, "chance": 1.0 / classes, "classes": classes, "dropped": dropped, "windows": len(test)}
    for name in PROBES if names is None else names:
        make, grid = PROBES[name]
        model, c, unconverged = probe(make(min(k, len(fit))), grid, z[fit], labels[fit], splits)   # k: at most the rows
        pred = model.predict(z[test])
        low, high = accuracy_interval(labels[test], pred, groups[test], draws, seed)
        out["probes"][name] = {"accuracy": float(balanced_accuracy_score(labels[test], pred)), "low": low,
                               "high": high, "C": c, "C_at_edge": None if grid is None else c in (min(grid), max(grid)),
                               "convergence_warnings": unconverged,
                               "fits": 1 if grid is None else len(grid) * len(splits) + 1}
    return out


def lda_view(z, labels, groups, seed=0):
    """(test, points, accuracy, dropped): a supervised linear view of a latent. A linear discriminant analysis (LDA,
    solver eigen, the shrinkage of Ledoit and Wolf) on the standardized columns, fit on the rows of half of the series
    (half_split). A class that one half misses leaves both halves, as in probe_split (dropped: these classes). test: the
    indices of the rows of the other half. points [len(test), 2 or 1]: their first linear discriminants. accuracy: the
    balanced accuracy of the LDA on them. With fewer than 2 classes left, it raises TooFewClasses."""
    labels = np.asarray(labels)
    fit, test = half_split(labels, groups, seed)
    missed = set(labels) - (set(labels[fit]) & set(labels[test]))
    fit, test = (rows[~np.isin(labels[rows], list(missed))] for rows in (fit, test))
    dropped = sorted(map(str, missed))
    if len(np.unique(labels[fit])) < 2:
        raise TooFewClasses(f"fewer than 2 classes stay, dropped: {dropped}")
    scaler = StandardScaler().fit(z[fit])
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto",
                                     n_components=min(2, len(np.unique(labels[fit])) - 1))
    lda.fit(scaler.transform(z[fit]), labels[fit])
    x = scaler.transform(z[test])
    return test, lda.transform(x), float(balanced_accuracy_score(labels[test], lda.predict(x))), dropped


# ----------------------------------------------------------------------------- the likeness of 2 latents

def linear_cka(x, y):
    """Linear CKA of 2 latents of the same rows (Kornblith and others 2019): ||Y^T X||^2 / (||X^T X|| ||Y^T Y||), with
    Frobenius norms and centered columns. It is 1 when Y is a rotation of X, with a scale and a shift."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0)
    y = np.asarray(y, dtype=np.float64) - np.mean(y, axis=0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def weighted_cka(x, y, w):
    """linear_cka of the rows of x and y, with row i taken w[i] times."""
    n = w.sum()
    mx, my = w @ x / n, w @ y / n
    xw, yw = x * w[:, None], y * w[:, None]
    cross = xw.T @ y / n - np.outer(mx, my)
    return float(np.linalg.norm(cross) ** 2 / (np.linalg.norm(xw.T @ x / n - np.outer(mx, mx))
                                               * np.linalg.norm(yw.T @ y / n - np.outer(my, my))))


def cka_interval(x, y, groups, draws=200, seed=0, level=0.95):
    """(low, high): linear_cka(x, y) -/+ z s. s: the standard deviation of the CKA over ``draws`` draws of the groups
    with replacement (a bootstrap of the series: the windows of a series are not independent). Each row takes the count
    of the draws of its group as its weight, the same in x and y. z: the quantile of the normal law for the central
    ``level``. A draw holds some rows 2 times or more, which moves its CKA up: thus the interval has the CKA of all the
    rows at its center, and the draws give only its width."""
    x, y = (np.asarray(z, dtype=np.float64) for z in (x, y))
    x32, y32 = ((z - z.mean(axis=0)).astype(np.float32) for z in (x, y))
    _, inverse = np.unique(groups, return_inverse=True)
    n = inverse.max() + 1
    rng = np.random.default_rng(seed)
    weights = lambda: np.bincount(rng.integers(0, n, n), minlength=n)[inverse].astype(np.float32)
    spread = NormalDist().inv_cdf(0.5 + level / 2) * np.std([weighted_cka(x32, y32, weights()) for _ in range(draws)])
    value = linear_cka(x, y)
    return value - spread, value + spread


def cka_map(xs, ys):
    """[len(xs), len(ys)]: linear_cka of each pair of layers of 2 models, each layer a latent of the same rows."""
    return np.array([[linear_cka(x, y) for y in ys] for x in xs])


def candidate_windows(n, groups=None, identity=None):
    """(first, codes): the first row of each window [m], in the order of the rows, and the group code of each row [n].
    ``identity``: one value for each row, the same value for the copies of a window (by default the row number).
    ``groups``: one value for each row (by default the identity). The copies of a window must be in one group, as
    linked_groups(series, identity) gives."""
    identity = np.arange(n) if identity is None else np.asarray(identity)
    _, first, window = np.unique(identity, return_index=True, return_inverse=True)
    codes = window if groups is None else np.unique(groups, return_inverse=True)[1]
    if np.any(codes != codes[first][window]):
        raise ValueError("the copies of a window are in 2 groups or more: give linked_groups(series, identity)")
    return np.sort(first), codes


def neighbours(z, k, groups=None, identity=None, block=1024):
    """[n, k]: the k nearest windows of each row of z by cosine, the nearest first, each window as its first row
    (candidate_windows). A window with copies is one candidate, with the latent of its first row: thus a set of copies
    takes one of the k places. The windows of the group of the row are not candidates, thus the row itself is not.
    Equal cosines go to the window of the first row. The rows go in blocks of ``block`` rows, which limits the
    memory."""
    u = unit_sphere(np.asarray(z, dtype=np.float64))
    first, codes = candidate_windows(len(u), groups, identity)
    if len(first) - np.bincount(codes[first]).max() < k:
        raise ValueError(f"neighbours: a row has fewer than k = {k} candidate windows")
    out = np.empty((len(u), k), dtype=np.int64)
    for start in range(0, len(u), block):
        rows = np.arange(start, min(start + block, len(u)))
        similarity = u[rows] @ u[first].T
        similarity[codes[rows, None] == codes[first][None, :]] = -np.inf
        out[rows] = first[np.argsort(-similarity, axis=1, kind="stable")[:, :k]]
    return out


def knn_chance(groups, k, identity=None):
    """The mutual kNN alignment of 2 independent latents, with the candidates of neighbours(z, k, groups, identity):
    the mean over the rows of k / m, for a row with m candidate windows. 2 random sets of k of m windows share k^2 / m
    windows on average."""
    first, codes = candidate_windows(len(groups), groups, identity)
    windows = np.bincount(codes[first], minlength=codes.max() + 1)   # the windows of each group
    return float(np.mean(k / (len(first) - windows[codes])))


def knn_overlap(na, nb):
    """The mean share of the neighbours of each row that 2 lists of neighbours [n, k] (neighbours) have in common.
    neighbours gives each window as its first row: thus the lists compare windows, not rows."""
    return float(np.mean([len(np.intersect1d(p, q, assume_unique=True)) for p, q in zip(na, nb)]) / na.shape[1])


def mutual_knn(a, b, k=10, groups=None, identity=None, block=1024):
    """The mutual kNN alignment of 2 latents of the same rows (Huh and others 2024): the mean over the rows of the share
    of the k nearest windows by cosine that both latents give. Each set of copies is one window, and the windows of
    the group of the row are not candidates (neighbours). Chance: knn_chance."""
    return knn_overlap(neighbours(a, k, groups, identity, block), neighbours(b, k, groups, identity, block))


# ----------------------------------------------------------------------------- the map from one latent to the other

def procrustes(source, target):
    """The orthogonal matrix Q [d, d] that makes ||source Q - target|| the smallest (orthogonal Procrustes): Q = U V^T
    of the SVD of source^T target."""
    u, _, vt = np.linalg.svd(source.T @ target)
    return u @ vt


def map_scores(pred, target, identity=None):
    """{"r2", "cosine", "top1"} of a map on held-out rows: R^2 against the variance of the target (the sums over all the
    columns), the mean cosine of each prediction with its target, and the share of the predictions whose nearest
    target by cosine has the identity of their own target. ``identity``: one value for each row, the same value for
    identical windows (by default the row number)."""
    residual = ((pred - target) ** 2).sum()
    total = ((target - target.mean(axis=0)) ** 2).sum()
    p, t = unit_sphere(pred), unit_sphere(target)
    identity = np.arange(len(t)) if identity is None else np.asarray(identity)
    top1 = identity[np.argmax(p @ t.T, axis=1)] == identity
    cosine = (p * t).sum(axis=1).mean()
    return {"r2": float(1.0 - residual / total), "cosine": float(cosine), "top1": float(top1.mean())}


def group_split(groups, test_share=0.2, seed=0):
    """(fit, test): bool masks of the rows. The groups go in a random order to the test rows until these hold
    ``test_share`` of the rows. Thus no group has rows on both sides."""
    names, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    before = np.cumsum(counts[order]) - counts[order]
    test = np.isin(inverse, order[before < test_share * len(groups)])
    return ~test, test


def prepare(source, target, fit, how):
    """(a, b): source [n, d1] and target [n, d2] on the unit sphere (normalize with ``how`` and the rows ``fit``), the
    narrower one with columns of zeros (zero_pad) to the width of the other."""
    width = max(source.shape[1], target.shape[1])
    return tuple(zero_pad(normalize(np.asarray(z, dtype=np.float64), fit, how), width) for z in (source, target))


def ridge_errors(source, target, groups, how):
    """[len(RIDGE_ALPHAS)]: the mean squared error of the ridge map from source to target with each alpha, the mean
    over SEARCH_FOLDS folds of the groups (GroupKFold). Each fold puts the rows on the unit sphere (prepare) with the
    mean of its own fit rows: no held-out row moves the centroid."""
    errors = []
    for train, held in GroupKFold(SEARCH_FOLDS).split(source, groups=groups):
        a, b = prepare(source, target, train, how)
        errors.append([np.mean((Ridge(alpha=alpha).fit(a[train], b[train]).predict(a[held]) - b[held]) ** 2)
                       for alpha in RIDGE_ALPHAS])
    return np.mean(errors, axis=0)


def rotation_fit(source, target, groups, how, seed=0, identity=None):
    """{"procrustes", "ridge", "null", "ridge_alpha"}: the map_scores of 3 maps from source [n, d1] to target [n, d2],
    on the held-out rows of group_split(groups). Both latents go on the unit sphere with the fit rows (prepare).
    procrustes: the orthogonal map. ridge: a linear map with an offset, the linear reference, with the alpha of the
    smallest ridge_errors on the fit rows. It minimizes only the squared error: on cosine and top-1 it can score lower
    than the rotation. null: the orthogonal map fit on shuffled pairs. ``identity``: the identity of the window of each
    row (map_scores)."""
    source, target, groups = np.asarray(source), np.asarray(target), np.asarray(groups)
    fit, test = group_split(groups, 0.2, seed)
    a, b = prepare(source, target, fit, how)
    alpha = float(RIDGE_ALPHAS[np.argmin(ridge_errors(source[fit], target[fit], groups[fit], how))])
    ridge = Ridge(alpha=alpha).fit(a[fit], b[fit])
    shuffled = np.random.default_rng(seed).permutation(int(fit.sum()))
    held = None if identity is None else np.asarray(identity)[test]
    return {"procrustes": map_scores(a[test] @ procrustes(a[fit], b[fit]), b[test], held),
            "ridge": map_scores(ridge.predict(a[test]), b[test], held),
            "null": map_scores(a[test] @ procrustes(a[fit], b[fit][shuffled]), b[test], held),
            "ridge_alpha": alpha}
