from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from .metrics import logistic_calibration
from .protocol import Indices, Matrix, Record, Reported, derive
from .uncertainty import (
    Observations,
    delong,
    indices_by_stratum,
    interval,
    paired,
    participant_pool,
)


def pooled_indices(data: Observations, n: int, seed: int) -> Indices:
    blocks = indices_by_stratum(data)
    rng = np.random.default_rng(seed)
    order = []
    for key in sorted(blocks):
        index = blocks[key]
        rows = rng.choice(index, size=(n, len(index)), replace=True)
        order.append(rows)
    return np.asarray(np.column_stack(order), dtype=np.int64)


def bootstrap_delong(first: Observations, second: Observations, indices: Indices) -> Record:
    paired(first, second)
    estimates = []
    deviations = []
    undefined = 0
    for row in indices:
        test = delong(first.labels[row], first.scores[row], second.scores[row])
        if test["status"] == "PASS":
            estimates.append(test["difference"])
            deviations.append(test["se"])
        else:
            undefined += 1
    result: Record = {"requested": len(indices), "defined": len(estimates), "singular": undefined}
    if not estimates:
        return {
            **result,
            "status": "BLOCKED",
            "reason": "All replicates have singular placement variance",
        }
    result["difference_percentiles"] = interval(np.array(estimates))
    result["median_standard_error"] = float(np.median(deviations))
    result["standard_error_percentiles"] = interval(np.array(deviations))
    result["status"] = "PASS"
    return result


def logistic_draws(data: Observations, index: Indices) -> tuple[Matrix, Matrix]:
    margin = logit(np.clip(data.scores, 1e-10, 1 - 1e-10))[index]
    outcome = data.labels[index]
    intercept = np.zeros(len(index))
    slope = np.ones(len(index))
    active = np.ones(len(index), dtype=bool)
    lower = np.where(outcome == 1, margin, np.inf).min(1)
    upper = np.where(outcome == 0, margin, -np.inf).max(1)
    upper_event = np.where(outcome == 1, margin, -np.inf).max(1)
    lower_control = np.where(outcome == 0, margin, np.inf).min(1)
    separated = (lower >= upper) | (upper_event <= lower_control)
    active[separated] = False
    converged = np.zeros(len(index), dtype=bool)
    for _ in range(80):
        positions = np.flatnonzero(active)
        if not positions.size:
            break
        z = margin[positions]
        y = outcome[positions]
        eta = intercept[positions, None] + slope[positions, None] * z
        probability = expit(eta)
        variance = probability * (1.0 - probability)
        residual = y - probability
        a = variance.sum(1)
        b = (variance * z).sum(1)
        c = (variance * z * z).sum(1)
        d = residual.sum(1)
        e = (residual * z).sum(1)
        det = a * c - b**2
        usable = det > 1e-14
        active[positions[~usable]] = False
        done = (np.maximum(abs(d), abs(e)) < 1e-7) & usable
        converged[positions[done]] = True
        active[positions[done]] = False
        move = usable & ~done
        offset = (c[move] * d[move] - b[move] * e[move]) / det[move]
        incline = (a[move] * e[move] - b[move] * d[move]) / det[move]
        max_change = np.max(abs(offset[:, None] + incline[:, None] * z[move]), axis=1)
        factor = 1.0 / np.maximum(max_change / 2.0, 1.0)
        index_moving = positions[move]
        intercept[index_moving] += offset * factor
        slope[index_moving] += incline * factor
    intercept[~converged] = np.nan
    slope[~converged] = np.nan
    return intercept, slope


def operating_draws(data: Observations, index: Indices, thresholds: list[float]) -> list[Record]:
    observations = data.labels[index] == 1
    positive = observations.sum(1)
    negative = (~observations).sum(1)
    probabilities = data.scores[index]
    results = []
    for threshold in thresholds:
        high = probabilities >= threshold
        tp = (high & observations).sum(1)
        fp = (high & ~observations).sum(1)
        net = (tp - fp * threshold / (1 - threshold)) / index.shape[1]
        miss = 1.0 - tp / positive
        false = fp / negative
        results.append(
            dict(
                threshold=threshold,
                missed=interval(miss),
                false_alarm=interval(false),
                per_100=interval(net * 100),
            )
        )
    return results


def summarize_regression(data: Observations, index: Indices) -> Record:
    baseline = logistic_calibration(data.labels, data.scores)
    valid = []
    slopes = []
    intercepts = []
    for start in range(0, len(index), 64):
        a, b = logistic_draws(data, index[start : start + 64])
        eligible = np.isfinite(a) & np.isfinite(b)
        valid.extend(eligible.tolist())
        slopes.extend(b[eligible].tolist())
        intercepts.extend(a[eligible].tolist())
    status: Record = {
        "slope": baseline["slope"],
        "intercept": baseline["intercept"],
        "fitted": sum(valid),
        "undefined": len(valid) - sum(valid),
    }
    if baseline["status"] != "PASS" or len(slopes) < 2:
        status.update(status="BLOCKED", reason="Calibration slope lacks finite replicate support")
    else:
        status.update(
            status="PASS",
            slope_interval=interval(np.array(slopes)),
            intercept_interval=interval(np.array(intercepts)),
        )
    return status


def primary_intervals(
    left: list[Observations], right: list[Observations], p: Reported, seed: int
) -> Record:
    a = participant_pool(left)
    b = participant_pool(right)
    paired(a, b)
    samples = pooled_indices(a, p.bootstrap, derive(seed, 476))
    fields: Record = {"paired_delong_resamples": bootstrap_delong(a, b, samples)}
    for key, obs in (("cotam", a), ("B4", b)):
        fields[key] = {
            "regression": summarize_regression(obs, samples),
            "operating": operating_draws(obs, samples, p.operating_points),
        }
    return fields
