"""The measures of a latent space, and of the likeness of 2 latent spaces (issue #525).

A latent is a matrix [n, d]: one row for each window. 2 latents of the same windows have the same rows.

- The quality of one latent: the eigenvalues of its covariance (dimensional collapse, Jing and others 2022), its
  effective rank RankMe (Garrido and others 2023), and the balanced accuracy of 5 probes on held-out series
  (probe_scores): LDA, a logistic regression, a linear SVM, an RBF SVM and a kNN. lda_view gives a supervised 2D view
  of the held-out series.
- The likeness of 2 latents: linear CKA (Kornblith and others 2019) with a bootstrap interval over the rows, and the
  mutual kNN alignment (Huh and others 2024).
- The map from one latent to the other (rotation_fit): an orthogonal Procrustes fit, a ridge fit (the upper
  reference), and the Procrustes fit on shuffled pairs (the null).
"""
import warnings
from statistics import NormalDist

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

NORMALIZATIONS = ("sphere", "centered")   # normalize: the unit sphere as the card says, or after the mean
RANKME_EPS = 1e-7                         # the epsilon of RankMe (Garrido and others 2023)
RIDGE_ALPHAS = np.logspace(-4, 4, 17)     # the alphas of the ridge reference: RidgeCV selects one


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
    ``fit`` (a bool mask), then the unit sphere."""
    if how == "sphere":
        return unit_sphere(z)
    if how == "centered":
        return unit_sphere(z - z[fit].mean(axis=0))
    raise ValueError(f"normalize: give one of {NORMALIZATIONS}, not {how!r}")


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


C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)   # the search of C of the logistic regression and of the 2 SVMs
SEARCH_FOLDS = 3                          # the folds of that search, by series on the fit half
# The probes of probe_scores: (the classifier for k neighbours, whether a search gives its C). Each one but the kNN
# reads the standardized columns. The kNN reads the latent as it is, by cosine.
PROBES = {
    "lda": (lambda k: LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"), False),
    "logistic": (lambda k: LogisticRegression(class_weight="balanced", max_iter=5000), True),
    "linear_svm": (lambda k: LinearSVC(class_weight="balanced", max_iter=20000), True),
    "rbf_svm": (lambda k: SVC(kernel="rbf", class_weight="balanced"), True),
    "knn": (lambda k: KNeighborsClassifier(n_neighbors=k, metric="cosine"), False),
}


def half_split(labels, groups, seed=0):
    """(fit, test): the row indices of 2 halves of the groups (the series), each class spread on both halves when it has
    2 groups or more (StratifiedGroupKFold, 2 folds). No group has rows on both sides."""
    with warnings.catch_warnings():   # a class with fewer groups than folds
        warnings.simplefilter("ignore", UserWarning)
        return next(StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(labels, labels, groups))


def accuracy_interval(labels, pred, groups, draws=200, seed=0, level=0.95):
    """(low, high): the central ``level`` interval of the balanced accuracy of the predictions ``pred`` over draws of
    the groups with replacement (a bootstrap of the series: the windows of a series are not independent)."""
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    rows_of = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    rng = np.random.default_rng(seed)
    values = [balanced_accuracy_score(labels[rows], pred[rows])
              for rows in (np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
                           for _ in range(draws))]
    tail = 50.0 * (1.0 - level)
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


def probe(estimator, search, z, labels, groups, fit, jobs):
    """(the classifier fit on the rows ``fit``, its C or None). ``search``: C from a search over C_GRID with
    SEARCH_FOLDS folds of the series of the fit rows (GroupKFold), by balanced accuracy."""
    model = estimator if isinstance(estimator, KNeighborsClassifier) else make_pipeline(StandardScaler(), estimator)
    if not search:
        return model.fit(z[fit], labels[fit]), None
    step = f"{model.steps[-1][0]}__C"
    grid = GridSearchCV(model, {step: list(C_GRID)}, cv=GroupKFold(SEARCH_FOLDS), scoring="balanced_accuracy",
                        n_jobs=jobs)
    grid.fit(z[fit], labels[fit], groups=groups[fit])
    return grid.best_estimator_, float(grid.best_params_[step])


def probe_scores(z, labels, groups, seed=0, k=10, jobs=1, draws=200):
    """{"probes": {name: {"accuracy", "low", "high", "C"}}, "chance", "classes", "dropped", "windows"}: the balanced
    accuracy of the classifiers of PROBES on the windows of held-out series. Each classifier fits the windows of half of
    the series (half_split, also the split of lda_view) and predicts the windows of the other half. The logistic
    regression and the SVMs weight the classes for a balanced fit. low and high: accuracy_interval. ``jobs``: the
    processes of the search of C. A class with fewer than 2 series cannot be held out: the probes drop it."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    dropped = [c for c in np.unique(labels) if len(np.unique(groups[labels == c])) < 2]
    keep = ~np.isin(labels, dropped)
    z, labels, groups = z[keep], labels[keep], groups[keep]
    fit, test = half_split(labels, groups, seed)
    out = {"probes": {}, "chance": 1.0 / len(np.unique(labels)), "classes": len(np.unique(labels)),
           "dropped": [str(c) for c in dropped], "windows": len(test)}
    with warnings.catch_warnings():   # a fold of the search can miss a class, and a large C can stop before convergence
        warnings.simplefilter("ignore", UserWarning)
        for name, (make, search) in PROBES.items():
            model, c = probe(make(min(k, len(fit))), search, z, labels, groups, fit, jobs)   # k: at most the fit rows
            pred = model.predict(z[test])
            low, high = accuracy_interval(labels[test], pred, groups[test], draws, seed)
            out["probes"][name] = {"accuracy": float(balanced_accuracy_score(labels[test], pred)), "low": low,
                                   "high": high, "C": c}
    return out


def lda_view(z, labels, groups, seed=0):
    """(test, points, accuracy): a supervised linear view of a latent. A linear discriminant analysis (LDA, solver
    eigen, the shrinkage of Ledoit and Wolf) on the standardized columns, fit on the rows of half of the series
    (half_split). test: the indices of the rows of the other half. points [len(test), 2 or 1]: their first linear
    discriminants. accuracy: the balanced accuracy of the LDA on them."""
    labels = np.asarray(labels)
    fit, test = half_split(labels, groups, seed)
    scaler = StandardScaler().fit(z[fit])
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto",
                                     n_components=min(2, len(np.unique(labels[fit])) - 1))
    lda.fit(scaler.transform(z[fit]), labels[fit])
    x = scaler.transform(z[test])
    with warnings.catch_warnings():   # a class of the test rows that the fit rows miss
        warnings.simplefilter("ignore", UserWarning)
        return test, lda.transform(x), float(balanced_accuracy_score(labels[test], lda.predict(x)))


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


def cka_interval(x, y, draws=200, seed=0, level=0.95):
    """(low, high): linear_cka(x, y) -/+ z s. s: the standard deviation of the CKA over ``draws`` draws of the rows with
    replacement (the bootstrap). z: the quantile of the normal law for the central ``level``. A draw holds some rows 2
    times or more, which moves its CKA up: thus the interval has the CKA of all the rows at its center, and the draws
    give only its width."""
    x, y = (np.asarray(z, dtype=np.float64) for z in (x, y))
    x32, y32 = ((z - z.mean(axis=0)).astype(np.float32) for z in (x, y))
    rng = np.random.default_rng(seed)
    counts = lambda: np.bincount(rng.integers(0, len(x), len(x)), minlength=len(x)).astype(np.float32)
    spread = NormalDist().inv_cdf(0.5 + level / 2) * np.std([weighted_cka(x32, y32, counts()) for _ in range(draws)])
    value = linear_cka(x, y)
    return value - spread, value + spread


def cka_map(xs, ys):
    """[len(xs), len(ys)]: linear_cka of each pair of layers of 2 models, each layer a latent of the same rows."""
    return np.array([[linear_cka(x, y) for y in ys] for x in xs])


def neighbours(z, k, block=1024):
    """[n, k]: the k nearest rows of each row of z by cosine, the row itself excluded. The rows go in blocks of
    ``block`` rows, which limits the memory."""
    u = unit_sphere(np.asarray(z, dtype=np.float64))
    out = np.empty((len(u), k), dtype=np.int64)
    for start in range(0, len(u), block):
        rows = np.arange(start, min(start + block, len(u)))
        similarity = u[rows] @ u.T
        similarity[rows - start, rows] = -np.inf
        out[rows] = np.argpartition(-similarity, k, axis=1)[:, :k]
    return out


def knn_overlap(na, nb):
    """The mean share of the neighbours of each row that 2 lists of neighbours [n, k] (neighbours) have in common."""
    return float(np.mean([len(np.intersect1d(p, q, assume_unique=True)) for p, q in zip(na, nb)]) / na.shape[1])


def mutual_knn(a, b, k=10, block=1024):
    """The mutual kNN alignment of 2 latents of the same rows (Huh and others 2024): the mean share of the k nearest
    rows by cosine that both latents give. Chance: k / (n - 1)."""
    return knn_overlap(neighbours(a, k, block), neighbours(b, k, block))


# ----------------------------------------------------------------------------- the map from one latent to the other

def procrustes(source, target):
    """The orthogonal matrix Q [d, d] that makes ||source Q - target|| the smallest (orthogonal Procrustes): Q = U V^T
    of the SVD of source^T target."""
    u, _, vt = np.linalg.svd(source.T @ target)
    return u @ vt


def map_scores(pred, target):
    """{"r2", "cosine", "top1"} of a map on held-out rows: R^2 against the variance of the target (the sums over all the
    columns), the mean cosine of each prediction with its target, and the share of the predictions whose nearest
    target by cosine is their own target."""
    residual = ((pred - target) ** 2).sum()
    total = ((target - target.mean(axis=0)) ** 2).sum()
    p, t = unit_sphere(pred), unit_sphere(target)
    top1 = np.argmax(p @ t.T, axis=1) == np.arange(len(t))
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


def rotation_fit(source, target, groups, how, seed=0):
    """{"procrustes", "ridge", "null"}: the map_scores of 3 maps from source [n, d1] to target [n, d2], on the held-out
    rows of group_split(groups). The narrower latent gets columns of zeros (zero_pad), and both go on the unit sphere
    (normalize with ``how``). procrustes: the orthogonal map. ridge: a linear map with an offset, the upper reference.
    null: the orthogonal map fit on shuffled pairs."""
    fit, test = group_split(groups, 0.2, seed)
    width = max(source.shape[1], target.shape[1])
    a, b = (zero_pad(normalize(np.asarray(z, dtype=np.float64), fit, how), width) for z in (source, target))
    ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(a[fit], b[fit])
    shuffled = np.random.default_rng(seed).permutation(int(fit.sum()))
    return {"procrustes": map_scores(a[test] @ procrustes(a[fit], b[fit]), b[test]),
            "ridge": map_scores(ridge.predict(a[test]), b[test]),
            "null": map_scores(a[test] @ procrustes(a[fit], b[fit][shuffled]), b[test])}
