from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, permutations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from .cohorts import OUTCOME, Arm, no_overlap
from .protocol import Indices, Matrix, Record, derive


@dataclass(frozen=True)
class Fold:
    family: str
    source: list[Arm]
    target: list[Arm]
    number: int = 0

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("A fold needs both partitions")
        no_overlap(self.source + self.target)
        for partition in (self.source, self.target):
            if len({a.name for a in partition}) != len(partition):
                raise ValueError("Repeated arm within a partition")
            if np.unique(np.concatenate([a.labels for a in partition])).size != 2:
                raise ValueError("Evaluation requires two observed classes")

    def key(self) -> str:
        left = "-".join(a.name for a in self.source)
        right = "-".join(a.name for a in self.target)
        return f"{self.family}.{left}_to_{right}.{self.number}"

    def metadata(self) -> Record:
        return {
            "key": self.key(),
            "design": self.family,
            "number": self.number,
            "from": [a.name for a in self.source],
            "to": [a.name for a in self.target],
            "train_n": sum(len(a.labels) for a in self.source),
            "test_n": sum(len(a.labels) for a in self.target),
            "endpoints": [OUTCOME[a.name] for a in self.target],
            "different_platform": all(
                s.platform != t.platform for s in self.source for t in self.target
            ),
            "different_region": all(s.region != t.region for s in self.source for t in self.target),
        }


def internal(arms: list[Arm], k: int, seed: int, family: str = "internal") -> list[Fold]:
    assignments = []
    for i, arm in enumerate(arms):
        if np.bincount(arm.labels.astype(int), minlength=2).min() < k:
            raise ValueError("Insufficient examples of each class for stratification")
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=derive(seed, i))
        assignments.append(list(splitter.split(np.zeros(len(arm.labels)), arm.labels)))
    plans = []
    for fold in range(k):
        train = []
        held = []
        for arm, order in zip(arms, assignments):
            left, right = order[fold]
            train.append(arm.subset(left))
            held.append(arm.subset(right))
        plans.append(Fold(family, train, held, fold))
    return plans


def transfer(arms: list[Arm], family: str) -> list[Fold]:
    if family == "loco":
        return [Fold(family, [a for a in arms if a.name != test.name], [test]) for test in arms]
    if family == "two_sources":
        return [
            Fold(family, list(pair), [t])
            for t in arms
            for pair in combinations([a for a in arms if a.name != t.name], 2)
        ]
    plans = []
    for a, b in permutations(arms, 2):
        conditions = {
            "directed": True,
            "same_region": a.region == b.region,
            "cross_region": a.region != b.region and a.platform == b.platform,
            "cross_platform": a.platform != b.platform,
            "paired": all("M" in arm.panels and "E" in arm.panels for arm in (a, b)),
        }
        if family not in conditions:
            raise ValueError("Unknown transfer design")
        if conditions[family]:
            plans.append(Fold(family, [a], [b]))
    return plans


def partition(arm: Arm, fraction: float, seed: int) -> tuple[Arm, Arm]:
    n = round(len(arm.keys) * fraction)
    train, test = train_test_split(
        np.arange(len(arm.keys)), train_size=n, random_state=seed, shuffle=True, stratify=arm.labels
    )
    return arm.subset(np.sort(train)), arm.subset(np.sort(test))


def random_splits(arms: list[Arm], seed: int, pooled: bool = False) -> list[Fold]:
    parts = [partition(a, 0.7, derive(seed, i)) for i, a in enumerate(arms)]
    if pooled:
        return [Fold("paired_holdout", [x for x, _ in parts], [y for _, y in parts])]
    return [Fold("random70", [x], [y]) for x, y in parts]


def subsamples(arms: list[Arm], repeats: int, fraction: float, seed: int) -> list[list[Arm]]:
    if fraction == 1:
        raise ValueError("Stability subsampling needs a held-out fraction")
    schedules = []
    for j, arm in enumerate(arms):
        rng = np.random.default_rng(derive(seed, j))
        classes = [np.flatnonzero(arm.labels == c) for c in (0, 1)]
        size = round(len(arm.keys) * fraction)
        positive = int(np.clip(round(size * arm.labels.mean()), 1, size - 1))
        sizes = (size - positive, positive)
        if any(n > len(batch) for n, batch in zip(sizes, classes)):
            raise ValueError("Cannot stratify source subsamples")
        schedule = []
        stores = [np.empty(0, dtype=np.int64) for _ in classes]
        for _ in range(repeats):
            parts = []
            for k, (rows, take) in enumerate(zip(classes, sizes)):
                omit = len(rows) - take
                if len(stores[k]) < omit:
                    stores[k] = rng.permutation(rows)
                excluded = stores[k][:omit]
                stores[k] = stores[k][omit:]
                parts.append(np.setdiff1d(rows, excluded))
            schedule.append(arm.subset(np.sort(np.concatenate(parts))))
        schedules.append(schedule)
    return [list(items) for items in zip(*schedules)]


def prevalence_sample(arm: Arm, rate: float, seed: int) -> Arm:
    if not 0 < rate < 1:
        raise ValueError("Prevalence must be interior")
    controls = np.flatnonzero(arm.labels == 0)
    cases = np.flatnonzero(arm.labels == 1)
    n = min(len(cases) / rate, len(controls) / (1 - rate))
    rng = np.random.default_rng(seed)
    keep_cases = rng.choice(cases, size=round(n * rate), replace=False)
    keep_controls = rng.choice(controls, size=round(n * (1 - rate)), replace=False)
    return arm.subset(np.sort(np.concatenate([keep_cases, keep_controls])))


def distort(arms: list[Arm], seed: int, noise: float | None = None) -> list[Arm]:
    result = []
    for i, a in enumerate(arms):
        rng = np.random.default_rng(derive(seed, i))
        if noise is None:
            y = rng.permutation(a.labels)
        else:
            y = np.where(rng.random(len(a.labels)) < noise, 1 - a.labels, a.labels)
        result.append(replace(a, labels=y))
    return result


def within_permute(y: Matrix, groups: tuple[str, ...], seed: int) -> Matrix:
    labels = y.copy()
    rng = np.random.default_rng(seed)
    for arm in sorted(set(groups)):
        indices: Indices = np.flatnonzero(np.array(groups) == arm)
        labels[indices] = rng.permutation(labels[indices])
    return labels
