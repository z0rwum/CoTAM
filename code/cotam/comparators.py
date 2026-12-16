from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import FactorAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .attention import tabnet
from .chemistry import Prepared
from .protocol import Engineering, Hyper, Mask, Matrix, derive


class Unavailable(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def logistic(x: Matrix, y: Matrix, other: Matrix, h: Hyper) -> Matrix:
    model = LogisticRegression(max_iter=2000, C=1 / h.regularization)
    model.fit(x, y)
    return np.asarray(model.predict_proba(other)[:, 1], dtype=float)


def boosted(x: Matrix, y: Matrix, other: Matrix, h: Hyper, d: Engineering, seed: int) -> Matrix:
    options = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_threads": d.threads,
        "learning_rate": h.rate,
        "num_leaves": 2**h.depth,
        "max_depth": h.depth,
        "min_data_in_leaf": h.leaf,
        "min_data_in_bin": 1,
        "verbosity": -1,
        "seed": seed % 2147483647,
        "lambda_l2": h.regularization,
        "force_col_wise": True,
    }
    model = lgb.train(options, lgb.Dataset(x, label=y), num_boost_round=h.trees)
    return np.asarray(model.predict(other, num_threads=d.threads), dtype=float)


def kernel_weights(kernels: list[Matrix], y: Matrix, penalty: float) -> Matrix:
    z = y - y.mean()
    target = np.outer(z, z)
    flattened = []
    for gram in kernels:
        centered = gram - gram.mean(0) - gram.mean(1)[:, None] + gram.mean()
        flattened.append(centered.ravel())
    design = np.column_stack(flattened)
    model = Ridge(alpha=penalty, positive=True, fit_intercept=False)
    model.fit(design, target.ravel())
    weights = np.asarray(model.coef_, float)
    if weights.sum() == 0:
        return np.full(len(kernels), 1 / len(kernels))
    return np.asarray(weights / weights.sum())


def multi_kernel(
    training: list[Matrix], testing: list[Matrix], y: Matrix, h: Hyper, seed: int
) -> Matrix:
    source = []
    cross = []
    for x, t in zip(training, testing):
        width = h.bandwidth / x.shape[1]
        source.append(rbf_kernel(x, x, gamma=width))
        cross.append(rbf_kernel(t, x, gamma=width))
    weights = kernel_weights(source, y, h.regularization)
    gram = np.tensordot(weights, np.stack(source), axes=1)
    transfer = np.tensordot(weights, np.stack(cross), axes=1)
    model = SVC(kernel="precomputed", probability=True, C=1 / h.regularization, random_state=seed)
    model.fit(gram, y)
    return np.asarray(model.predict_proba(transfer)[:, 1])


def stacking(data: Prepared, tags: tuple[str, ...], h: Hyper, d: Engineering, seed: int) -> Matrix:
    if "C" not in tags or len(tags) < 2:
        raise Unavailable("Stacking needs clinical and omic measurements")
    y = data.y
    groups = [("C",), tuple(tag for tag in tags if tag != "C")]
    folds = min(d.inner, int(np.bincount(y.astype(int)).min()))
    if folds < 2:
        raise Unavailable("Insufficient cases for cross-fitting")
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    meta = np.empty((len(y), 2))
    test = np.empty((len(data.assess.groups), 2))
    for j, group in enumerate(groups):
        x = data.source.matrix(group)
        held = data.assess.matrix(group)
        for i, (left, right) in enumerate(splitter.split(x, y)):
            if j == 0:
                meta[right, j] = logistic(x[left], y[left], x[right], h)
            else:
                meta[right, j] = boosted(x[left], y[left], x[right], h, d, derive(seed, i))
        if j == 0:
            test[:, j] = logistic(x, y, held, h)
        else:
            test[:, j] = boosted(x, y, held, h, d, seed)
    return logistic(meta, y, test, h)


def imputed_pair(data: Prepared, h: Hyper, d: Engineering, seed: int) -> Matrix:
    if not {"M", "E"} <= data.names.keys():
        raise Unavailable("Cross-modal regression needs paired features")
    src = data.source
    dst = data.assess
    train = src.measured["M"] & src.measured["E"]
    if train.sum() < 2 or not dst.measured["M"].any():
        raise Unavailable("No paired training rows or no measured evaluation metagenome")
    mapping = Ridge(alpha=h.regularization)
    mapping.fit(src.values["M"][train], src.values["E"][train])

    def augment(m: Matrix, e: Matrix, mask: Mask) -> Matrix:
        values = e.copy()
        values[~mask] = mapping.predict(m)[~mask]
        return np.column_stack((m, values))

    use = src.measured["M"]
    x = augment(src.values["M"], src.values["E"], src.measured["E"])
    other = augment(dst.values["M"], dst.values["E"], dst.measured["E"])
    return boosted(x[use], data.y[use], other, h, d, seed)


def foundation(x: Matrix, y: Matrix, other: Matrix, d: Engineering, seed: int) -> Matrix:
    if d.foundation_weights is None or not Path(d.foundation_weights).is_file():
        raise Unavailable("B13 requires a supplied local TabPFN v2 weight file")
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as exc:
        raise Unavailable("Optional TabPFN v2 package absent") from exc
    model = TabPFNClassifier(model_path=d.foundation_weights, device="cpu", random_state=seed)
    model.fit(x, y.astype(int))
    return np.asarray(model.predict_proba(other)[:, 1])


def available(data: Prepared) -> tuple[str, ...]:
    return tuple(
        k for k in data.names if data.source.measured[k].any() and data.reference.measured[k].any()
    )


def evaluate_baseline(key: str, data: Prepared, h: Hyper, d: Engineering, seed: int) -> Matrix:
    tags = available(data)
    train = data.source
    held = data.assess
    y = data.y
    n = len(held.groups)
    if key == "majority":
        return np.full(n, float(y.mean() >= 0.5))
    if key == "cohort":
        return logistic(train.identifiers(), y, held.identifiers(), h)
    if key == "B12":
        return stacking(data, tags, h, d, seed)
    if key == "B9":
        return imputed_pair(data, h, d, seed)
    if key in ("B1", "B2", "B3"):
        tag = {"B1": "C", "B2": "M", "B3": "E"}[key]
        if tag not in tags:
            raise Unavailable(f"No shared {tag} measurements")
        use = train.measured[tag]
        x = train.values[tag][use]
        t = held.values[tag]
        y = y[use]
        if np.unique(y).size < 2:
            raise Unavailable("Single-class measurement subset")
        if key == "B1":
            return logistic(x, y, t, h)
        if key == "B2":
            forest = RandomForestClassifier(
                n_estimators=h.trees,
                max_depth=h.depth,
                min_samples_leaf=h.leaf,
                random_state=seed,
                n_jobs=d.threads,
            )
            forest.fit(x, y)
            return np.asarray(forest.predict_proba(t)[:, 1])
        return boosted(x, y, t, h, d, seed)
    if not tags:
        raise Unavailable("No common feature space")
    x = train.matrix(tags)
    t = held.matrix(tags)
    if key == "random":
        rng = np.random.default_rng(seed)
        x = rng.normal(size=x.shape)
        t = rng.normal(size=t.shape)
    if key in ("B4", "B11", "rank", "clr_only", "random"):
        return boosted(x, y, t, h, d, seed)
    if key == "B5":
        scores = [
            boosted(train.values[tag], y, held.values[tag], h, d, derive(seed, i))
            for i, tag in enumerate(tags)
        ]
        return np.asarray(np.mean(scores, axis=0))
    if key == "B6":
        return multi_kernel(
            [train.values[k] for k in tags], [held.values[k] for k in tags], y, h, seed
        )
    if key in ("B7", "B8"):
        k = min(h.components, x.shape[1], len(y) - 1)
        transform: Any
        if key == "B7":
            transform = PLSRegression(n_components=k, scale=False)
            transform.fit(x, y)
        else:
            transform = FactorAnalysis(n_components=k, random_state=seed)
            transform.fit(x)
        return logistic(transform.transform(x), y, transform.transform(t), h)
    if key == "B10":
        return tabnet(x, y, t, h, d, seed)
    if key == "B13":
        return foundation(x, y, t, d, seed)
    raise ValueError(f"Unknown comparator {key}")
