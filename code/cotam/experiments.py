from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from omegaconf import OmegaConf

from .cohorts import Arm
from .design import Fold, distort, internal, partition, prevalence_sample, random_splits, transfer
from .protocol import Protocol, derive
from .public import pair_inputs
from .selection import BACKBONES, COMPARATORS

VARIANTS = (
    "cotam",
    "uncoupled",
    "no_transport",
    "no_clr",
    "fixed",
    "no_sparsity",
    "no_stability",
    "no_clinical",
    "prior",
    "post",
    "mask_M",
    "mask_E",
    "permuted",
    "permuted_after",
    "covariate_interactions",
    "multiple",
)
METHODS = VARIANTS + COMPARATORS + BACKBONES


@dataclass(frozen=True)
class Run:
    fold: Fold
    method: str
    seed: int
    repeat: int = 0

    def key(self) -> str:
        return f"{self.fold.key()}.{self.method}.{self.repeat}"

    def changed(self, noise: float | None) -> Run:
        if self.method != "permuted" and noise is None:
            return self
        labels = distort(self.fold.source, derive(self.seed, self.repeat, 602), noise)
        return replace(self, fold=replace(self.fold, source=labels))


@dataclass(frozen=True)
class Series:
    name: str
    methods: tuple[str, ...]
    folds: list[Fold]
    seed: int
    noise: float | None = None

    def jobs(self, p: Protocol) -> list[Run]:
        jobs = []
        for i, fold in enumerate(self.folds):
            for method in self.methods:
                n = p.paper.permutations if method in ("permuted", "permuted_after") else 1
                for r in range(n):
                    state = derive(self.seed, i, r)
                    job = Run(fold, method, state, r)
                    jobs.append(job.changed(self.noise))
        return jobs


def stratum(arms: list[Arm], key: str) -> Arm:
    found = [a for a in arms if a.name == key]
    if len(found) != 1:
        raise ValueError("Study arm is missing or ambiguous")
    return found[0]


def split_design(arms: list[Arm], key: str, p: Protocol) -> list[Fold]:
    seed = p.defaults.seed
    if key in ("within_I", "within_II", "within_III"):
        return internal([stratum(arms, key.split("_")[1])], p.defaults.outer, seed, key)
    if key in ("genomes", "compounds"):
        pairs = pair_inputs(arms, "M" if key == "genomes" else "E")
        return [Fold(key, f.source, f.target) for f in transfer(pairs, "directed")]
    if key in ("internal_I", "internal_IV", "serum"):
        tag = {"internal_I": "I", "internal_IV": "IV", "serum": "III"}[key]
        return internal([stratum(arms, tag)], p.defaults.outer, seed, key)
    if key == "random70":
        return random_splits(arms, seed)
    if key == "paired_holdout":
        return random_splits([stratum(arms, k) for k in ("I", "II")], seed, True)
    if key == "masked":
        return [
            Fold("masked", [stratum(arms, "I")], [stratum(arms, target)])
            for target in ("II", "III")
        ]
    return transfer(arms, key)


def specification() -> dict[str, dict[str, list[str]]]:
    config = OmegaConf.load(Path(__file__).with_name("comparisons.yaml"))
    items = OmegaConf.to_container(config, resolve=True)
    if not isinstance(items, dict):
        raise ValueError("Expected an experiment mapping")
    result = {}
    for title, group in items.items():
        if not group["methods"] or not set(group["methods"]) <= set(METHODS):
            raise ValueError("Unknown analysis method")
        result[str(title)] = {"methods": list(group["methods"]), "designs": list(group["designs"])}
    return result


def size_series(arms: list[Arm], p: Protocol) -> dict[str, list[Arm]]:
    index = stratum(arms, "IV")
    seed = p.defaults.seed
    panels = {}
    for fraction in p.paper.sample_sizes:
        if fraction == 1:
            keep = index
        else:
            keep, _ = partition(index, fraction, seed)
        panels[f"size_{fraction:g}"] = [keep if a.name == index.name else a for a in arms]
    return panels


def rate_series(arms: list[Arm], p: Protocol) -> dict[str, list[Arm]]:
    index = stratum(arms, "IV")
    panels = {}
    for rate in p.paper.rates:
        keep = prevalence_sample(index, rate, p.defaults.seed)
        panels[f"prevalence_{rate:g}"] = [keep if a.name == index.name else a for a in arms]
    return panels


def plan(arms: list[Arm], experiment: str, p: Protocol) -> list[Series]:
    spec = specification()
    if experiment not in spec:
        raise ValueError("Unknown analysis group")
    designs = spec[experiment]["designs"]
    methods = tuple(spec[experiment]["methods"])
    panels = {experiment: arms}
    if experiment == "size":
        panels = size_series(arms, p)
    if experiment == "prevalence":
        panels = rate_series(arms, p)
    series = []
    for key, group in panels.items():
        for design in designs:
            folds = split_design(group, design, p)
            name = f"{key}.{design}"
            if experiment == "noise":
                for level in [0.0, *p.paper.noise]:
                    series.append(
                        Series(f"{name}.{level:g}", methods, folds, p.defaults.seed, level)
                    )
            else:
                series.append(Series(name, methods, folds, p.defaults.seed))
    return series
