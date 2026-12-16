from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

Matrix = NDArray[np.float64]
Indices = NDArray[np.int64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]


@dataclass(frozen=True)
class Reported:
    prevalence: float
    followup: int
    trials: int
    refits: int
    fraction: float
    keep: float
    bootstrap: int
    permutations: int
    bins: int
    lower: float
    upper: float
    parity: float
    improvement: float
    sample_sizes: list[float]
    rates: list[float]
    noise: list[float]
    operating_points: list[float]


@dataclass(frozen=True)
class Engineering:
    seed: int
    zero_fraction: float
    neighbors: int
    imputation_draws: int
    outer: int
    inner: int
    tolerance: float
    iterations: int
    decay: float
    minimum_gamma: float
    anneal_patience: int
    max_proposals: int
    tilt: float
    step_size: float
    epochs: int
    batch: int
    width: int
    neural_rate: float
    dropout: float
    attention_heads: int
    threads: int
    threshold_step: float
    interaction_limit: int
    foundation_weights: str | None


@dataclass(frozen=True)
class Hyper:
    trees: int
    depth: int
    leaf: int
    rate: float
    eta: float
    lambda_m: float
    lambda_e: float
    temperature: float
    gamma: float
    regularization: float
    components: int
    bandwidth: float


@dataclass(frozen=True)
class Protocol:
    paper: Reported
    defaults: Engineering
    space: dict[str, list[float]]

    def candidates(self, seed: int) -> list[Hyper]:
        rng = np.random.default_rng(seed)
        options = []
        for _ in range(self.paper.trials):
            trial: Record = {}
            for name, bounds in self.space.items():
                lo, hi = bounds
                if name in ("trees", "depth", "leaf", "components"):
                    trial[name] = int(rng.integers(int(lo), int(hi) + 1))
                else:
                    trial[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            options.append(Hyper(**trial))
        return options


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def derive(seed: int, *keys: int) -> int:
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1)[0])


def load_protocol(path: Path | None = None, overrides: list[str] | None = None) -> Protocol:
    source = path or Path(__file__).with_name("transfer.yaml")
    settings = OmegaConf.load(source)
    OmegaConf.set_struct(settings, True)
    merged = OmegaConf.merge(settings, OmegaConf.from_dotlist(overrides or []))
    raw = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("Protocol must be a mapping")
    p = Reported(**raw["paper"])
    d = Engineering(**raw["defaults"])
    bounds = raw["space"]
    if set(bounds) != set(Hyper.__annotations__):
        raise ValueError("Search dimensions do not match learner parameters")
    for key, (left, right) in bounds.items():
        if not 0 < left <= right or not np.isfinite(right):
            raise ValueError(f"Invalid search interval for {key}")
    for x in (
        p.prevalence,
        p.keep,
        p.fraction,
        d.zero_fraction,
        *p.sample_sizes,
        *p.rates,
        *p.noise,
    ):
        if not 0 < x <= 1:
            raise ValueError("Fraction outside (0,1]")
    if min(d.inner, d.outer, p.bootstrap, d.imputation_draws) < 2:
        raise ValueError("Need at least two folds, resamples and imputations")
    if (
        min(
            p.trials,
            p.refits,
            p.permutations,
            d.threads,
            d.neighbors,
            d.iterations,
            d.epochs,
            d.batch,
            d.max_proposals,
            p.bins,
            d.anneal_patience,
        )
        < 1
    ):
        raise ValueError("Counts must be positive")
    if not 0 < p.lower < p.upper < 1 or not 0 < d.decay < 1:
        raise ValueError("Check threshold range and annealing decay")
    if d.width % d.attention_heads or not 0 <= d.dropout < 1:
        raise ValueError("Invalid attention dimensions")
    if min(d.minimum_gamma, d.threshold_step, d.tolerance, d.neural_rate, d.step_size) <= 0:
        raise ValueError("Positive numerical parameters required")
    return Protocol(p, d, bounds)
