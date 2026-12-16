from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import torch
from scipy.special import expit

from .protocol import Engineering, Hyper, Indices, Matrix, Record, derive


def binary_loss(scores: Matrix, y: Matrix) -> Matrix:
    if y.shape != scores.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Binary risk needs one target per score")
    return np.asarray(np.logaddexp(0, scores) - scores * y)


def risk_objective(
    scores: Matrix, y: Matrix, costs: dict[str, float], penalty: float, h: Hyper
) -> float:
    loss = float(binary_loss(scores, y).mean())
    loss += h.lambda_m * costs.get("M", 0.0) + h.lambda_e * costs.get("E", 0.0)
    return loss + h.eta * penalty


def gradient(scores: Matrix, y: Matrix) -> tuple[Matrix, Matrix, float]:
    logits = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    truth = torch.tensor(y, dtype=torch.float64)
    risk = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth, reduction="sum")
    torch.autograd.backward(risk)
    if logits.grad is None:
        raise RuntimeError("Missing logit gradients")
    probability = logits.detach().sigmoid()
    curvature = probability * (1 - probability)
    return logits.grad.numpy().copy(), curvature.numpy(), float(risk.detach()) / len(y)


def proximal_step(
    slope: float, curve: float, old: Matrix, share: Matrix, eta: float, bound: float
) -> float:
    if curve <= 0 or bound <= 0 or slope == 0:
        return 0.0
    active = share > 0
    fraction = share[active]
    history = old[active]
    if abs(slope) <= eta * np.sqrt(fraction[history == 0]).sum():
        return 0.0
    low = 0.0
    high = min(bound, abs(slope) / curve)
    if eta > 0:
        for _ in range(40):
            point = (low + high) / 2
            denominator = np.sqrt(history + fraction * point**2)
            derivative = (
                curve * point - abs(slope) + eta * float(np.sum(fraction * point / denominator))
            )
            if derivative > 0:
                high = point
            else:
                low = point
    return float(-np.sign(slope) * high)


def leaf_output(node: Record, x: Matrix) -> Matrix:
    result = np.empty(len(x))

    def walk(item: Record, rows: Indices) -> None:
        if "leaf_value" in item:
            result[rows] = item["leaf_value"]
            return
        column = item["split_feature"]
        left = x[rows, column] <= item["threshold"]
        walk(item["left_child"], rows[left])
        walk(item["right_child"], rows[~left])

    walk(node, np.arange(len(x)))
    return result


@dataclass(frozen=True)
class Stage:
    structure: Record
    step: float
    fractions: Matrix
    columns: Indices


@dataclass
class Ensemble:
    intercept: float
    width: int
    blocks: tuple[str, ...]
    seed: int
    stages: list[Stage] = field(default_factory=list)
    history: list[float] = field(default_factory=list)

    def margins(self, x: Matrix) -> Matrix:
        if x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Wrong or nonfinite evaluation features")
        out = np.full(len(x), self.intercept, dtype=float)
        for stage in self.stages:
            out += stage.step * leaf_output(stage.structure, x)
        return out

    def used(self) -> Indices:
        if not self.stages:
            return np.array([], dtype=np.int64)
        return np.asarray(
            np.unique(np.concatenate([s.columns for s in self.stages])), dtype=np.int64
        )

    def squared_norm(self) -> Matrix:
        total = np.zeros(len(self.blocks))
        for stage in self.stages:
            total += stage.fractions * stage.step**2
        return total

    def penalty(self) -> float:
        return float(np.sqrt(self.squared_norm()).sum())

    def record(self) -> Record:
        stages = [
            dict(
                structure=s.structure,
                step=s.step,
                fractions=s.fractions.tolist(),
                columns=s.columns.tolist(),
            )
            for s in self.stages
        ]
        return dict(
            intercept=self.intercept,
            width=self.width,
            blocks=self.blocks,
            seed=self.seed,
            stages=stages,
            history=self.history,
        )

    @classmethod
    def restore(cls, data: Record) -> Ensemble:
        result = cls(data["intercept"], data["width"], tuple(data["blocks"]), data["seed"])
        result.history = list(data["history"])
        for entry in data["stages"]:
            weights = np.array(entry["fractions"], float)
            columns = np.array(entry["columns"], dtype=np.int64)
            if weights.shape != (len(result.blocks),) or not np.isclose(weights.sum(), 1):
                raise ValueError("Corrupt gain fractions")
            if np.any(columns < 0) or np.any(columns >= result.width):
                raise ValueError("Invalid feature reference")
            result.stages.append(Stage(entry["structure"], entry["step"], weights, columns))
        return result


def tree_direction(
    x: Matrix, responses: Matrix, mass: Matrix, h: Hyper, d: Engineering, seed: int
) -> tuple[Record, Matrix]:
    dataset = lgb.Dataset(x, label=responses, weight=mass * len(mass), free_raw_data=True)
    options = {
        "objective": "regression",
        "num_threads": d.threads,
        "verbosity": -1,
        "num_leaves": 2**h.depth,
        "max_depth": h.depth,
        "min_data_in_leaf": h.leaf,
        "min_data_in_bin": 1,
        "learning_rate": 1.0,
        "boost_from_average": False,
        "lambda_l2": h.regularization,
        "seed": seed % 2147483647,
        "force_col_wise": True,
        "deterministic": True,
        "feature_pre_filter": False,
    }
    model = lgb.train(options, dataset, num_boost_round=1)
    root = model.dump_model()["tree_info"][0]["tree_structure"]
    gain = model.feature_importance(importance_type="gain")
    return root, np.asarray(gain, dtype=float)


def boost(
    x: Matrix,
    y: Matrix,
    groups: tuple[str, ...],
    weights: dict[str, float],
    mass: Matrix,
    h: Hyper,
    d: Engineering,
    seed: int,
) -> Ensemble:
    if x.shape != (len(y), len(groups)) or not np.isfinite(x).all():
        raise ValueError("Invalid boosting design")
    if not 0 < y.mean() < 1 or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Both classes required")
    if mass.shape != y.shape or not np.isclose(mass.sum(), 1) or np.any(mass < 0):
        raise ValueError("Invalid source marginal")
    blocks = tuple(dict.fromkeys(groups))
    membership = np.array([[g == tag for g in groups] for tag in blocks], float)
    scale = np.array([weights[g] for g in blocks])
    intercept = float(np.log(y.mean() / (1 - y.mean())))
    fit = Ensemble(intercept, x.shape[1], blocks, seed)
    logits = np.full(len(y), intercept)
    norms = np.zeros(len(blocks))
    fit.history.append(float(binary_loss(logits, y).mean()))
    if not groups:
        return fit
    for iteration in range(h.trees):
        grad, hessian, loss = gradient(logits, y)
        root, gain = tree_direction(x, -grad, mass, h, d, derive(seed, iteration))
        if gain.sum() <= 0:
            break
        share = (membership @ gain) / gain.sum()
        direction = leaf_output(root, x)
        slope = float(np.mean(grad * direction))
        curvature = float(np.mean(hessian * direction**2))
        bound = d.step_size * float(share @ scale)
        change = proximal_step(slope, curvature, norms, share, h.eta, bound)
        step = h.rate * change
        old_total = loss + h.eta * float(np.sqrt(norms).sum())
        while abs(step) > 1e-12:
            candidate = logits + step * direction
            updated = norms + share * step**2
            risk = float(binary_loss(candidate, y).mean())
            if risk + h.eta * float(np.sqrt(updated).sum()) < old_total:
                break
            step /= 2
        if abs(step) <= 1e-12:
            break
        fit.stages.append(Stage(root, step, share, np.flatnonzero(gain > 0)))
        logits, norms = candidate, updated
        fit.history.append(risk)
    return fit


def heldout_scores(fit: Ensemble, features: Matrix) -> Matrix:
    return np.asarray(expit(fit.margins(features)))
