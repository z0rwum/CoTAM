from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, xlogy

from .chemistry import Prepared
from .protocol import Engineering, Mask, Matrix, Record


@dataclass(frozen=True)
class Plan:
    joint: Matrix
    distance: float
    entropy: float
    value: float
    error: float
    iterations: int
    source_dual: Matrix
    target_dual: Matrix

    def diagnostics(self) -> Record:
        return dict(
            distance=self.distance,
            entropy=self.entropy,
            objective=self.value,
            residual=self.error,
            iterations=self.iterations,
        )


def squared_distances(source: Matrix, target: Matrix) -> Matrix:
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("Incompatible block dimensions")
    xx = np.einsum("ij,ij->i", source, source)
    yy = np.einsum("ij,ij->i", target, target)
    return np.asarray(np.maximum(xx[:, None] + yy[None, :] - 2 * (source @ target.T), 0.0))


def probability(mass: Matrix) -> Matrix:
    if not mass.size or np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ValueError("Mass must be finite and strictly positive")
    return np.asarray(mass / mass.sum())


def balance_dual(
    cost: Matrix, a: Matrix, b: Matrix, epsilon: float, start: Matrix, limit: int
) -> tuple[Matrix, Matrix, Matrix, int]:
    def dual(point: Matrix) -> tuple[float, Matrix]:
        logits = (point[None, :] - cost) / epsilon
        normal = logsumexp(logits, axis=1)
        joint = a[:, None] * np.exp(logits - normal[:, None])
        value = epsilon * float(a @ normal) - float(point @ b)
        return value, joint.sum(axis=0) - b

    solution = minimize(
        dual,
        start - start.mean(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": limit, "gtol": 1e-12, "ftol": 1e-15, "maxls": 50},
    )
    v = solution.x
    extra = 0
    if len(v) <= 512:
        for _ in range(min(limit, 20)):
            mass = a[:, None] * softmax((v[None, :] - cost) / epsilon, axis=1)
            column = mass.sum(axis=0)
            error = column - b
            discrepancy = np.linalg.norm(error)
            if discrepancy < 1e-11:
                break
            jacobian = np.diag(column) - mass.T @ (mass / a[:, None])
            correction = np.linalg.lstsq(jacobian, error, rcond=1e-12)[0]
            scale = epsilon
            for _ in range(24):
                candidate = v - scale * correction
                _, new_error = dual(candidate)
                if np.linalg.norm(new_error) < discrepancy:
                    v = candidate
                    break
                scale *= 0.5
            else:
                break
            extra += 1
    scores = (v[None, :] - cost) / epsilon
    normal = logsumexp(scores, axis=1)
    u = epsilon * (np.log(a) - normal)
    joint = a[:, None] * np.exp(scores - normal[:, None])
    return joint, u, v, int(solution.nit) + extra


def sinkhorn(
    cost: Matrix, a: Matrix, b: Matrix, gamma: float, tolerance: float, limit: int
) -> Plan:
    if gamma <= 0 or tolerance <= 0 or limit < 1 or not np.isfinite(cost).all():
        raise ValueError("Invalid transport problem")
    if cost.shape != (a.size, b.size) or a.ndim != 1 or b.ndim != 1:
        raise ValueError("Cost and marginal sizes disagree")
    a, b = probability(a), probability(b)
    loga, logb = np.log(a), np.log(b)
    u, v = np.zeros_like(a), np.zeros_like(b)
    high = max(gamma, float(np.max(cost)) * 0.25)
    warmups = min(8, int(np.ceil(np.log2(high / gamma))))
    spent = 0
    for epsilon in np.geomspace(high, gamma, warmups + 1):
        kernel = -cost / epsilon
        f, g = u / epsilon, v / epsilon
        budget = min(limit, 200) if epsilon == gamma else min(30, limit)
        for k in range(budget):
            f = loga - logsumexp(kernel + g[None, :], axis=1)
            g = logb - logsumexp(kernel + f[:, None], axis=0)
            spent += 1
            if k % 5 == 0 or k + 1 == budget:
                logplan = kernel + f[:, None] + g[None, :]
                joint = np.exp(logplan)
                row = np.max(np.abs(joint.sum(axis=1) - a))
                column = np.max(np.abs(joint.sum(axis=0) - b))
                error = float(max(row, column))
                if error <= tolerance:
                    break
        u, v = f * epsilon, g * epsilon
    if error > tolerance and limit > 1:
        joint, u, v, steps = balance_dual(cost, a, b, gamma, v, limit)
        spent += steps
        error = float(max(np.abs(joint.sum(0) - b).max(), np.abs(joint.sum(1) - a).max()))
    if not np.isfinite(error) or error > tolerance:
        raise ArithmeticError(f"Transport marginal residual {error:.3g} exceeds tolerance")
    distance = float(np.sum(cost * joint))
    entropy = float(np.sum(xlogy(joint, joint) - joint))
    shift = float(a @ u)
    return Plan(
        joint, distance, entropy, distance + gamma * entropy, error, spent, u - shift, v + shift
    )


@dataclass(frozen=True)
class BlockCost:
    matrix: Matrix
    left: Mask
    right: Mask


def cost_matrices(data: Prepared, tags: tuple[str, ...]) -> dict[str, BlockCost]:
    result = {}
    for name in tags:
        if name == "C":
            continue
        left = data.source.measured[name]
        right = data.reference.measured[name]
        if left.any() and right.any():
            x = data.source.geometry[name][left]
            t = data.reference.geometry[name][right]
            result[name] = BlockCost(squared_distances(x, t), left, right)
    return result


def solve_blocks(
    costs: dict[str, BlockCost], a: Matrix, b: Matrix, gamma: float, defaults: Engineering
) -> dict[str, Plan]:
    return {
        tag: sinkhorn(
            c.matrix, a[c.left], b[c.right], gamma, defaults.tolerance, defaults.iterations
        )
        for tag, c in costs.items()
    }


def simplex(values: dict[str, float], temperature: float) -> dict[str, float]:
    if not values or temperature <= 0:
        raise ValueError("No measured omics or invalid temperature")
    logits = -np.array(list(values.values())) / temperature
    weights = softmax(logits)
    return {name: float(w) for name, w in zip(values, weights)}


def update_marginals(
    costs: dict[str, BlockCost],
    plans: dict[str, Plan],
    a: Matrix,
    b: Matrix,
    errors: Matrix,
    tilt: float,
) -> tuple[Matrix, Matrix]:
    left = np.zeros_like(a)
    right = np.zeros_like(b)
    for tag, plan in plans.items():
        block = costs[tag]
        left[block.left] += plan.source_dual / (np.std(plan.source_dual) + 1e-12)
        right[block.right] += plan.target_dual / (np.std(plan.target_dual) + 1e-12)
    hard = (errors - errors.mean()) / (errors.std() + 1e-12)
    left /= max(1, len(plans))
    right /= max(1, len(plans))
    a_new = softmax(np.log(a) + tilt * np.clip(hard - left, -3, 3))
    b_new = softmax(np.log(b) - tilt * np.clip(right, -3, 3))
    return np.asarray(a_new), np.asarray(b_new)
