from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.impute import KNNImputer

from .cohorts import ARMS, BLOCKS, Arm, Panel
from .protocol import Mask, Matrix, Protocol, Record, derive


def closure(data: Matrix) -> Matrix:
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Compositions require finite nonnegative entries")
    total = data.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("Cannot close an empty composition")
    return np.asarray(data / total, dtype=float)


def clr(proportions: Matrix, delta: float) -> Matrix:
    if not 0 < delta <= 1:
        raise ValueError("Zero replacement is outside the simplex")
    logged = np.log(np.where(proportions == 0, delta, proportions))
    return np.asarray(logged - logged.mean(axis=1, keepdims=True))


def prevalent(panel: Panel, cutoff: float) -> tuple[str, ...]:
    observed = np.mean(panel.values > 0, axis=0) >= cutoff
    return tuple(k for k, ok in zip(panel.names, observed) if ok)


def common_panels(arms: list[Arm], cutoff: float) -> tuple[dict[str, tuple[str, ...]], Record]:
    retained = {}
    counts: Record = {}
    for block in BLOCKS:
        pools = []
        for arm in arms:
            if block not in arm.panels:
                continue
            panel = arm.panels[block]
            passed = panel.names if block == "C" else prevalent(panel, cutoff)
            counts.setdefault(arm.name, {})[block] = dict(
                candidate=len(panel.names), passed=len(passed)
            )
            pools.append(passed)
        if pools:
            common = set.intersection(*(set(group) for group in pools))
            if common:
                retained[block] = tuple(n for n in pools[0] if n in common)
            for record in counts.values():
                if block in record:
                    record[block]["shared"] = len(common)
    return retained, counts


def multiple_fill(reference: Matrix, other: Matrix, draw: int, seed: int) -> tuple[Matrix, Matrix]:
    import importlib

    importlib.import_module("sklearn.experimental.enable_iterative_imputer")
    from sklearn.impute import IterativeImputer

    estimator = IterativeImputer(
        sample_posterior=True,
        random_state=derive(seed, draw),
        min_value=0.0,
        n_nearest_features=min(20, reference.shape[1]),
    )
    train = estimator.fit_transform(reference)
    held = estimator.transform(other)
    return np.asarray(train), np.asarray(held)


def fill(
    reference: Matrix, other: Matrix, p: Protocol, seed: int, draw: int | None
) -> tuple[Matrix, Matrix]:
    if np.isfinite(reference).all() and np.isfinite(other).all():
        return reference.copy(), other.copy()
    if np.isnan(reference).all(axis=0).any():
        raise ValueError("No fitting observation for a retained feature")
    if draw is not None:
        return multiple_fill(reference, other, draw, seed)
    model = KNNImputer(n_neighbors=min(p.defaults.neighbors, len(reference)))
    return model.fit_transform(reference), model.transform(other)


def center(reference: Matrix, other: Matrix) -> tuple[Matrix, Matrix]:
    location = reference.mean(axis=0)
    scale = reference.std(axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    return (reference - location) / scale, (other - location) / scale


def normal_scores(reference: Matrix, other: Matrix) -> tuple[Matrix, Matrix]:
    n = reference.shape[0]
    train = ndtri((rankdata(reference, axis=0) - 0.5) / n)
    transformed = np.empty_like(other)
    for j, values in enumerate(reference.T):
        order = np.argsort(values)
        transformed[:, j] = np.interp(other[:, j], values[order], train[order, j])
    return np.asarray(train), transformed


@dataclass(frozen=True)
class Representation:
    raw: Matrix
    embedded: Matrix
    scaled: Matrix


def process_pair(
    ref: Matrix, other: Matrix, tag: str, p: Protocol, mode: str, seed: int, draw: int | None
) -> tuple[Representation, Representation]:
    train, held = fill(ref, other, p, seed, draw)
    if tag == "C":
        left, right = center(train, held)
        if mode != "scale":
            for j in (1, 4, 6):
                left[:, j] = train[:, j]
                right[:, j] = held[:, j]
        return Representation(train, left, left), Representation(held, right, right)
    if mode in ("raw", "rank", "scale"):
        x, y = train, held
    else:
        a, b = closure(train), closure(held)
        delta = float(np.min(a[a > 0])) * p.defaults.zero_fraction
        x, y = clr(a, delta), clr(b, delta)
    if mode == "rank":
        u, v = normal_scores(x, y)
    elif mode == "clr_only":
        u, v = x, y
    else:
        u, v = center(x, y)
    if mode == "prior":
        x, y = u, v
    return Representation(train, x, u), Representation(held, y, v)


@dataclass(frozen=True)
class Batch:
    values: dict[str, Matrix]
    geometry: dict[str, Matrix]
    measured: dict[str, Mask]
    groups: tuple[str, ...]

    def matrix(self, tags: tuple[str, ...]) -> Matrix:
        if not tags or not set(tags) <= self.values.keys():
            raise ValueError("Required panel unavailable")
        return np.column_stack([self.values[k] for k in tags])

    def identifiers(self) -> Matrix:
        return np.asarray([[float(k == a) for a in ARMS] for k in self.groups])


@dataclass(frozen=True)
class Prepared:
    source: Batch
    reference: Batch
    assess: Batch
    y: Matrix
    names: dict[str, tuple[str, ...]]
    counts: Record


def stack(
    arms: list[Arm], data: dict[str, dict[str, Representation]], names: dict[str, tuple[str, ...]]
) -> Batch:
    groups = tuple(a.name for a in arms for _ in a.keys)
    values = {}
    geometry = {}
    present = {}
    for tag, columns in names.items():
        scaled = []
        actual = []
        masks = []
        for a in arms:
            entry = data[a.name].get(tag)
            n = len(a.keys)
            masks.append(np.full(n, entry is not None, dtype=bool))
            if entry is None:
                zeros = np.zeros((n, len(columns)))
                scaled.append(zeros)
                actual.append(zeros)
            else:
                scaled.append(entry.scaled)
                actual.append(entry.embedded)
        values[tag] = np.vstack(scaled)
        geometry[tag] = np.vstack(actual)
        present[tag] = np.concatenate(masks)
    return Batch(values, geometry, present, groups)


def prepare(
    source: list[Arm],
    target: list[Arm],
    assessment: list[Arm],
    p: Protocol,
    mode: str,
    seed: int,
    draw: int | None = None,
    interactions: bool = False,
) -> Prepared:
    fits = {arm.name: arm for arm in source}
    for test in target:
        fits.setdefault(test.name, test)
    queries = {arm.name: arm for arm in assessment}
    if not queries.keys() <= fits.keys():
        raise ValueError("Missing preprocessing reference")
    names, counts = common_panels(list(fits.values()), p.paper.prevalence)
    fit_data: dict[str, dict[str, Representation]] = {}
    eval_data: dict[str, dict[str, Representation]] = {}
    for i, (name, arm) in enumerate(fits.items()):
        fit_data[name] = {}
        eval_data[name] = {}
        query = queries.get(name, arm)
        for j, (tag, columns) in enumerate(names.items()):
            if tag not in arm.panels:
                continue
            ref = arm.panels[tag].select(columns).values
            other = query.panels[tag].select(columns).values
            left, right = process_pair(ref, other, tag, p, mode, derive(seed, i, j), draw)
            fit_data[name][tag] = left
            eval_data[name][tag] = right
    reference = [fits[a.name] for a in target]
    batches = (
        stack(source, fit_data, names),
        stack(reference, fit_data, names),
        stack(assessment, eval_data, names),
    )
    if interactions:
        if "C" not in names:
            raise ValueError("Covariate interactions require clinical data")
        names["C"] += tuple(f"{g}.{c}" for g in ARMS for c in names["C"])
        for batch in batches:
            covariates = batch.values["C"]
            product = covariates[:, None, :] * batch.identifiers()[:, :, None]
            batch.values["C"] = np.column_stack([covariates, product.reshape(len(covariates), -1)])
    labels = np.concatenate([a.labels for a in source])
    return Prepared(*batches, labels, names, counts)
