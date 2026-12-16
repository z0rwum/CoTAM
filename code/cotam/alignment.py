from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .boost import Ensemble, binary_loss, boost, risk_objective
from .chemistry import Prepared, center
from .design import within_permute
from .protocol import Hyper, Matrix, Protocol, Record, derive
from .transport import BlockCost, Plan, cost_matrices, simplex, solve_blocks, update_marginals


@dataclass(frozen=True)
class Layout:
    x: Matrix
    held: Matrix
    names: tuple[str, ...]
    tags: tuple[str, ...]
    weights: dict[str, float]

    def restrict(self, retained: set[str]) -> Layout:
        use = np.array(
            [name in retained or group == "C" for name, group in zip(self.names, self.tags)]
        )
        return Layout(
            self.x[:, use],
            self.held[:, use],
            tuple(n for n, ok in zip(self.names, use) if ok),
            tuple(t for t, ok in zip(self.tags, use) if ok),
            self.weights,
        )


@dataclass(frozen=True)
class Solution:
    model: Ensemble
    design: Layout
    plans: dict[str, Plan]
    gamma: float
    objective: float
    marginal: Matrix
    target_mass: Matrix
    decisions: list[Record]

    def active(self) -> set[str]:
        return {self.design.names[i] for i in self.model.used()}

    def details(self) -> Record:
        return dict(
            terms={k: v.diagnostics() for k, v in self.plans.items()},
            gamma=self.gamma,
            weights=self.design.weights,
            objective=self.objective,
            decisions=self.decisions,
            retained=len(self.design.names),
            active=len(self.active()),
            stages=len(self.model.stages),
            loss=self.model.history,
        )


def supported(data: Prepared, variant: str) -> tuple[str, ...]:
    tags = []
    for key in ("M", "E", "C"):
        if key not in data.names or not data.source.measured[key].any():
            continue
        if key == "C" and variant == "no_clinical":
            continue
        if key in ("M", "E") and not data.reference.measured[key].any():
            if variant != "mask_" + key:
                continue
        tags.append(key)
    if not {"M", "E"}.intersection(tags):
        raise ValueError("Source and destination need a shared omic panel")
    return tuple(tags)


def assemble(
    data: Prepared,
    tags: tuple[str, ...],
    weights: dict[str, float],
    variant: str,
    mask_assessment: bool,
) -> Layout:
    xs = []
    held = []
    names: list[str] = []
    groups = []
    for key in tags:
        source = data.source.values[key]
        validation = data.assess.values[key].copy()
        if mask_assessment and variant == "mask_" + key:
            available = data.source.measured[key]
            validation[:] = source[available].mean(axis=0)
        if variant == "post" and key != "C":
            source, validation = center(source * weights[key], validation * weights[key])
        else:
            source = source * weights[key]
            validation = validation * weights[key]
        xs.append(source)
        held.append(validation)
        names.extend(key + "." + name for name in data.names[key])
        groups.extend([key] * source.shape[1])
    return Layout(np.column_stack(xs), np.column_stack(held), tuple(names), tuple(groups), weights)


def fusion(
    tags: tuple[str, ...], plans: dict[str, Plan], h: Hyper, variant: str
) -> dict[str, float]:
    values = {name: plans[name].value for name in tags if name in plans}
    omics = [name for name in tags if name != "C"]
    if variant == "fixed" or not values:
        weights = {name: 1.0 / len(omics) for name in omics}
    else:
        weights = simplex(values, h.temperature)
        for key in omics:
            weights.setdefault(key, 0.0)
    if "C" in tags:
        weights["C"] = 1.0
    return weights


def solve_stage(
    data: Prepared,
    h: Hyper,
    p: Protocol,
    variant: str,
    tags: tuple[str, ...],
    costs: dict[str, BlockCost],
    mass: Matrix,
    target_mass: Matrix,
    gamma: float,
    seed: int,
    validation: Matrix | None,
    selected: set[str] | None,
) -> Solution:
    plans = solve_blocks(costs, mass, target_mass, gamma, p.defaults)
    weights = fusion(tags, plans, h, variant)
    layout = assemble(data, tags, weights, variant, validation is None)
    if selected is not None:
        layout = layout.restrict(selected)
    model = boost(layout.x, data.y, layout.tags, weights, mass, h, p.defaults, seed)
    values = {tag: plan.value for tag, plan in plans.items()}
    if variant == "uncoupled":
        values = {}
    score = risk_objective(model.margins(layout.x), data.y, values, model.penalty(), h)
    return Solution(model, layout, plans, gamma, score, mass, target_mass, [])


def align(
    data: Prepared,
    h: Hyper,
    p: Protocol,
    variant: str,
    seed: int,
    validation: Matrix | None = None,
    selected: set[str] | None = None,
) -> Solution:
    if variant == "no_sparsity":
        h = replace(h, eta=0.0)
    if variant == "uncoupled":
        h = replace(h, gamma=float(np.sqrt(np.prod(p.space["gamma"]))))
    tags = supported(data, variant)
    costs = {} if variant == "no_transport" else cost_matrices(data, tags)
    a = np.full(len(data.y), 1.0 / len(data.y))
    n = len(data.reference.groups)
    b = np.full(n, 1.0 / n)
    best: Solution | None = None
    best_score = float("inf")
    gamma = h.gamma
    stale = 0
    trace = []
    d = p.defaults
    limit = 1 if not costs or variant == "uncoupled" else d.max_proposals
    for i in range(limit):
        trial = solve_stage(
            data, h, p, variant, tags, costs, a, b, gamma, seed, validation, selected
        )
        loss = trial.model.history[-1]
        if validation is not None:
            logits = trial.model.margins(trial.design.held)
            loss = float(binary_loss(logits, validation).mean())
        merit = trial.objective
        if validation is not None:
            merit += loss - trial.model.history[-1]
        trace.append(dict(gamma=gamma, risk=loss, criterion=merit, proposal=i))
        if merit < best_score:
            best = trial
            best_score = merit
            stale = 0
        else:
            stale += 1
        if best is None or stale >= d.anneal_patience or i + 1 == limit:
            break
        if validation is not None:
            if loss < min((x["risk"] for x in trace[:-1]), default=float("inf")):
                gamma = max(d.minimum_gamma, gamma * d.decay)
        residuals = binary_loss(best.model.margins(best.design.x), data.y)
        a, b = update_marginals(
            costs, best.plans, best.marginal, best.target_mass, residuals, d.tilt / (1 + stale)
        )
    if best is None:
        raise ArithmeticError("No finite alignment objective")
    if variant == "permuted_after":
        shuffled = within_permute(data.y, data.source.groups, derive(seed, 88))
        refit = boost(
            best.design.x,
            shuffled,
            best.design.tags,
            best.design.weights,
            best.marginal,
            h,
            d,
            seed,
        )
        terms = {k: v.value for k, v in best.plans.items()}
        value = risk_objective(refit.margins(best.design.x), shuffled, terms, refit.penalty(), h)
        best = replace(best, model=refit, objective=value)
    return replace(best, decisions=trace)
