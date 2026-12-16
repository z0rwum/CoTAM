from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata

from .metrics import curves, validate
from .protocol import Indices, Matrix, Record, Reported


@dataclass(frozen=True)
class Observations:
    identities: tuple[str, ...]
    labels: Matrix
    scores: Matrix
    groups: tuple[str, ...]

    def __post_init__(self) -> None:
        validate(self.labels, self.scores)
        if len(self.identities) != len(self.scores) or len(self.groups) != len(self.labels):
            raise ValueError("Participant and score counts disagree")
        if len(set(self.identities)) != len(self.identities):
            raise ValueError("Repeated participant within evaluation fold")

    def subset(self, rows: Indices) -> Observations:
        return Observations(
            tuple(self.identities[i] for i in rows),
            self.labels[rows],
            self.scores[rows],
            tuple(self.groups[i] for i in rows),
        )


def paired(first: Observations, second: Observations) -> None:
    if first.identities != second.identities or first.groups != second.groups:
        raise ValueError("Participant order or stratum differs")
    if not np.array_equal(first.labels, second.labels):
        raise ValueError("Different outcome assignment in paired test")


def placements(labels: Matrix, score: Matrix) -> tuple[Matrix, Matrix]:
    positive = score[labels == 1]
    negative = score[labels == 0]
    n = len(positive)
    m = len(negative)
    ranks = rankdata(np.concatenate((positive, negative)))
    case = (ranks[:n] - rankdata(positive)) / m
    control = 1 - (ranks[n:] - rankdata(negative)) / n
    return case, control


def delong(y: Matrix, first: Matrix, second: Matrix) -> Record:
    validate(y, first)
    validate(y, second)
    a, b = placements(y, first)
    c, d = placements(y, second)
    if min(len(a), len(b)) < 2:
        return {"status": "BLOCKED", "reason": "Insufficient subjects per class"}
    delta = float(a.mean() - c.mean())
    variance = float(np.var(a - c, ddof=1) / len(a) + np.var(b - d, ddof=1) / len(b))
    se = variance**0.5
    if se == 0:
        return {"status": "BLOCKED", "difference": delta, "reason": "No placement variance"}
    z = delta / se
    critical = norm.ppf(0.975)
    return dict(
        status="PASS",
        difference=delta,
        se=se,
        z=z,
        p_two_sided=float(2 * norm.sf(abs(z))),
        lower=delta - critical * se,
        upper=delta + critical * se,
    )


def interval(draws: Matrix) -> list[float]:
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def participant_pool(folds: list[Observations]) -> Observations:
    participants: dict[str, tuple[str, float, list[float]]] = {}
    for fold in folds:
        for key, group, label, score in zip(fold.identities, fold.groups, fold.labels, fold.scores):
            row = participants.setdefault(key, (group, float(label), []))
            if row[:2] != (group, label):
                raise ValueError("Repeated participant has inconsistent outcome or group")
            row[2].append(float(score))
    return Observations(
        tuple(participants),
        np.array([v[1] for v in participants.values()]),
        np.array([np.mean(v[2]) for v in participants.values()]),
        tuple(v[0] for v in participants.values()),
    )


def indices_by_stratum(fold: Observations) -> dict[tuple[str, int], Indices]:
    strata = {}
    for name in sorted(set(fold.groups)):
        for y in (0, 1):
            use = (np.array(fold.groups) == name) & (fold.labels == y)
            if use.any():
                strata[(name, y)] = np.flatnonzero(use)
    return strata


def statistic(fold: Observations, rows: Indices) -> Matrix:
    y = fold.labels[rows]
    p = fold.scores[rows]
    auc, pr = curves(y, p).areas()
    return np.array([auc, pr, np.mean((p - y) ** 2)])


def fold_bootstrap(
    folds: list[Observations], reps: int, seed: int, reference: list[Observations] | None = None
) -> tuple[Matrix, Matrix]:
    if not folds or reps < 2:
        raise ValueError("Need folds and repeated samples")
    if reference is not None:
        if len(folds) != len(reference):
            raise ValueError("Missing paired folds")
        for left, right in zip(folds, reference):
            paired(left, right)
    point = np.zeros((len(folds), 3))
    replicates = np.empty((reps, len(folds), 3))
    lookup: dict[tuple[str, ...], Indices] = {}
    rng = np.random.default_rng(seed)
    for i, fold in enumerate(folds):
        all_rows = np.arange(len(fold.labels))
        point[i] = statistic(fold, all_rows)
        if reference is not None:
            point[i] -= statistic(reference[i], all_rows)
        chunks = []
        for rows in indices_by_stratum(fold).values():
            sorted_rows = np.array(sorted(rows, key=lambda k: fold.identities[k]), dtype=np.int64)
            key = tuple(fold.identities[k] for k in sorted_rows)
            if key not in lookup:
                lookup[key] = rng.integers(0, len(rows), size=(reps, len(rows)), dtype=np.int64)
            chunks.append(sorted_rows[lookup[key]])
        indexes = np.column_stack(chunks)
        for j, idx in enumerate(indexes):
            replicates[j, i] = statistic(fold, idx)
            if reference is not None:
                replicates[j, i] -= statistic(reference[i], idx)
    return point, replicates


def summarize_bootstrap(point: Matrix, draw: Matrix) -> Record:
    summary: Record = {}
    for column, key in enumerate(("auroc", "auprc", "brier")):
        observed = point[:, column]
        replicates = draw[:, :, column]
        mean = observed.mean()
        summary[key] = {
            "mean": float(mean),
            "interval": interval(replicates.mean(axis=1)),
            "sem": (
                float(observed.std(ddof=1) / len(observed) ** 0.5) if len(observed) > 1 else None
            ),
            "folds": [
                {"value": float(x), "interval": interval(replicates[:, i])}
                for i, x in enumerate(observed)
            ],
        }
    return summary


def comparison(
    left: list[Observations], right: list[Observations], rules: Reported, seed: int, internal: bool
) -> Record:
    point, replicates = fold_bootstrap(left, rules.bootstrap, seed, right)
    result = summarize_bootstrap(point, replicates)
    a, b = participant_pool(left), participant_pool(right)
    paired(a, b)
    result["pooled_delong"] = delong(a.labels, a.scores, b.scores)
    difference = result["auroc"]["mean"]
    lo, hi = result["auroc"]["interval"]
    if internal:
        result["parity_by_point"] = abs(difference) < rules.parity
        result["interval_inside_margin"] = lo > -rules.parity and hi < rules.parity
    else:
        result["improvement"] = difference >= rules.improvement and lo > 0
    return result


def by_endpoint(folds: list[Observations]) -> dict[str, list[Observations]]:
    result: dict[str, list[Observations]] = {}
    families = {
        "disease": ("I", "II"),
        "frequent": ("III",),
        "annual": ("IV",),
        "exacerbation_related": ("III", "IV"),
    }
    for fold in folds:
        for key, names in families.items():
            rows = np.flatnonzero(np.isin(fold.groups, names))
            if len(np.unique(fold.labels[rows])) == 2:
                result.setdefault(key, []).append(fold.subset(rows))
    return result
