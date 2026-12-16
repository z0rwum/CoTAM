from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm

from .protocol import Matrix, Protocol, Record


def validate(y: Matrix, scores: Matrix) -> None:
    if y.ndim != 1 or scores.shape != y.shape or not y.size:
        raise ValueError("Expected a score for every participant")
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("Discrimination requires two binary classes")
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Probability outside unit interval")


@dataclass(frozen=True)
class Curves:
    threshold: Matrix
    recall: Matrix
    false_positive: Matrix
    precision: Matrix

    def areas(self) -> tuple[float, float]:
        roc = float(np.diff(self.false_positive) @ ((self.recall[1:] + self.recall[:-1]) / 2))
        pr = float(np.diff(self.recall) @ self.precision[1:])
        return roc, pr

    def points(self) -> Record:
        return dict(
            threshold=self.threshold[1:].tolist(),
            sensitivity=self.recall[1:].tolist(),
            false_positive_rate=self.false_positive[1:].tolist(),
            precision=self.precision[1:].tolist(),
        )


def curves(y: Matrix, scores: Matrix) -> Curves:
    validate(y, scores)
    order = np.argsort(-scores, kind="stable")
    levels = scores[order]
    ends = np.r_[np.flatnonzero(levels[1:] != levels[:-1]), y.size - 1]
    cumulative = np.cumsum(y[order])
    true = cumulative[ends]
    predicted = ends + 1
    false = predicted - true
    return Curves(
        np.r_[np.inf, levels[ends]],
        np.r_[0.0, true / true[-1]],
        np.r_[0.0, false / false[-1]],
        np.r_[1.0, true / predicted],
    )


def calibration_bins(y: Matrix, p: Matrix, k: int) -> tuple[list[Record], float]:
    if k < 1:
        raise ValueError("Bin count must be positive")
    indexes = np.minimum((p * k).astype(int), k - 1)
    rows = []
    ece = 0.0
    for i in range(k):
        subset = indexes == i
        n = int(subset.sum())
        row: Record = {"left": i / k, "right": (i + 1) / k, "n": n}
        if n:
            observed = float(y[subset].mean())
            mean = float(p[subset].mean())
            row.update(observed=observed, mean=mean)
            ece += n * abs(observed - mean) / len(y)
        rows.append(row)
    return rows, ece


def logistic_calibration(y: Matrix, p: Matrix) -> Record:
    margin = logit(np.clip(p, 1e-10, 1 - 1e-10))
    if np.ptp(margin) < 1e-10:
        return {"status": "BLOCKED", "reason": "Constant score", "slope": None, "intercept": None}
    cases = margin[y == 1]
    controls = margin[y == 0]
    if cases.min() >= controls.max() or controls.min() >= cases.max():
        return {"status": "BLOCKED", "reason": "Separation", "slope": None, "intercept": None}
    design = np.column_stack((np.ones_like(y), margin))

    def likelihood(coef: Matrix) -> tuple[float, Matrix]:
        linear = design @ coef
        objective = float(np.sum(np.logaddexp(0, linear) - y * linear))
        return objective, design.T @ (expit(linear) - y)

    result = minimize(likelihood, np.array([0.0, 1.0]), jac=True, method="BFGS", tol=1e-8)
    if np.max(np.abs(result.jac)) > 1e-5:
        return {
            "status": "FAIL",
            "reason": "Logistic fit did not converge",
            "slope": None,
            "intercept": None,
        }
    intercept, slope = map(float, result.x)
    fitted = expit(design @ result.x)
    information = design.T @ ((fitted * (1 - fitted))[:, None] * design)
    cov = np.linalg.pinv(information)
    se = np.sqrt(np.diag(cov))
    z = norm.ppf(0.975)
    grid = np.linspace(0.01, 0.99, 99)
    return dict(
        status="PASS",
        slope=slope,
        intercept=intercept,
        slope_wald=[slope - z * se[1], slope + z * se[1]],
        intercept_wald=[intercept - z * se[0], intercept + z * se[0]],
        grid=grid.tolist(),
        implied=expit(intercept + slope * logit(grid)).tolist(),
    )


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    tn: int
    fn: int

    def decisions(self, t: float) -> Record:
        n = self.tp + self.fp + self.tn + self.fn
        odds = t / (1 - t)
        treated = (self.tp - self.fp * odds) / n
        all_cases = (self.tp + self.fn - (self.fp + self.tn) * odds) / n
        return {
            "threshold": t,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "missed_fraction": self.fn / (self.tp + self.fn),
            "false_alarm_fraction": self.fp / (self.tn + self.fp),
            "net_benefit": treated,
            "per_100": 100 * treated,
            "treat_all": all_cases,
            "treat_none": 0.0,
        }


def contingency(y: Matrix, scores: Matrix, threshold: float) -> Counts:
    if not 0 < threshold < 1:
        raise ValueError("Decision threshold must be interior")
    positive = scores >= threshold
    event = y == 1
    return Counts(
        int(np.sum(positive & event)),
        int(np.sum(positive & ~event)),
        int(np.sum(~positive & ~event)),
        int(np.sum(~positive & event)),
    )


def evaluate(y: Matrix, scores: Matrix, p: Protocol) -> Record:
    trace = curves(y, scores)
    auc, ap = trace.areas()
    bins, ece = calibration_bins(y, scores, p.paper.bins)
    thresholds = np.arange(p.paper.lower, p.paper.upper, p.defaults.threshold_step)
    grid = np.unique(np.round(np.r_[thresholds, p.paper.upper, p.paper.operating_points], 10))
    decision = [contingency(y, scores, float(t)).decisions(float(t)) for t in grid]
    return dict(
        n=len(y),
        positive=int(y.sum()),
        auroc=auc,
        auprc=ap,
        brier=float(np.mean((y - scores) ** 2)),
        ece=ece,
        bins=bins,
        calibration=logistic_calibration(y, scores),
        decision=decision,
        operating=[r for r in decision if r["threshold"] in p.paper.operating_points],
        curves=trace.points(),
    )


def proportions(first: tuple[int, int], second: tuple[int, int]) -> Record:
    a, n = first
    b, m = second
    if n <= 0 or m <= 0 or not 0 <= a <= n or not 0 <= b <= m:
        raise ValueError("Invalid event denominators")
    pooled = (a + b) / (n + m)
    diff = a / n - b / m
    variance = pooled * (1 - pooled) * (1 / n + 1 / m)
    if variance == 0:
        return {"status": "BLOCKED", "reason": "No variation in outcome"}
    z = diff / np.sqrt(variance)
    return dict(status="PASS", difference=diff, z=float(z), p_two_sided=float(2 * norm.sf(abs(z))))
