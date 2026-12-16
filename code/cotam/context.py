from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .chemistry import closure, clr
from .cohorts import Arm, read_cohorts, read_table
from .protocol import Matrix, Protocol, Record, derive, load_protocol
from .storage import write_json


@dataclass(frozen=True)
class Reference:
    microbial: pd.DataFrame
    metabolites: pd.DataFrame
    studies: pd.Series

    @classmethod
    def load(cls, root: Path) -> Reference:
        microbes = read_table(root / "community.tsv")
        metabolites = read_table(root / "metabolites.tsv")
        samples = read_table(root / "studies.tsv")
        for block in (microbes, metabolites):
            if set(block.index) != set(samples.index):
                raise ValueError("Auxiliary study sample keys do not coincide")
            x = block.to_numpy(dtype=float)
            if not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("Reference chemistry requires complete nonnegative values")
        if samples["study"].isna().any():
            raise ValueError("Reference study labels missing")
        return cls(microbes.loc[samples.index], metabolites.loc[samples.index], samples["study"])


def within_study(frame: pd.DataFrame, zero: float) -> pd.DataFrame:
    x = frame.to_numpy(dtype=float)
    keep = (x > 0).any(axis=0)
    if np.count_nonzero(keep) < 2:
        raise ValueError("Reference simplex requires two nonempty columns")
    compositions = closure(x[:, keep])
    delta = float(np.min(compositions[compositions > 0])) * zero
    z = clr(compositions, delta)
    return pd.DataFrame(z, index=frame.index, columns=frame.columns[keep])


def feature_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = pd.read_csv(path, sep="\t", dtype=str)
    if set(pairs.columns) != {"taxon", "metabolite"}:
        raise ValueError("Expected taxon and metabolite pair columns")
    if pairs.isna().any().any() or pairs.duplicated().any():
        raise ValueError("Pair list must be complete and unique")
    return list(zip(pairs["taxon"], pairs["metabolite"]))


def correlation_bootstrap(x: Matrix, y: Matrix, repeats: int, seed: int) -> Record:
    n = len(x)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"status": "BLOCKED", "reason": "Low support or constant ranks", "n": n}
    observed = float(spearmanr(x, y).statistic)
    states = np.random.default_rng(seed)
    scratch = []
    remaining = repeats
    while remaining > 0:
        count = min(remaining, 128)
        indices = states.integers(0, n, (count, n))
        rx = rankdata(x[indices], axis=1)
        ry = rankdata(y[indices], axis=1)
        rx -= (n + 1) / 2
        ry -= (n + 1) / 2
        denominator = np.linalg.norm(rx, axis=1) * np.linalg.norm(ry, axis=1)
        valid = denominator > 0
        numerator = np.sum(rx * ry, axis=1)
        scratch.extend((numerator[valid] / denominator[valid]).tolist())
        remaining -= count
    if not scratch:
        return {"status": "BLOCKED", "reason": "No nonconstant bootstrap sample", "n": n}
    lo, hi = np.quantile(scratch, [0.025, 0.975])
    return dict(
        status="PASS", n=n, rho=observed, lower=float(lo), upper=float(hi), valid=len(scratch)
    )


def associations(reference: Reference, pairs: list[tuple[str, str]], p: Protocol) -> list[Record]:
    records = []
    studies = reference.studies.unique()
    for i, name in enumerate(studies):
        use = reference.studies == name
        m = within_study(reference.microbial.loc[use], p.defaults.zero_fraction)
        e = within_study(reference.metabolites.loc[use], p.defaults.zero_fraction)
        for j, (taxon, compound) in enumerate(pairs):
            key: Record = {"stratum": i, "taxon": taxon, "metabolite": compound}
            if taxon not in m or compound not in e:
                key.update(status="BLOCKED", reason="No measurement for this pair")
            else:
                result = correlation_bootstrap(
                    m[taxon].to_numpy(),
                    e[compound].to_numpy(),
                    p.paper.bootstrap,
                    derive(p.defaults.seed, i, j),
                )
                key.update(result)
            records.append(key)
    return records


def agreement(records: list[Record]) -> list[Record]:
    keys = {(item["taxon"], item["metabolite"]) for item in records}
    summary = []
    for microbe, metabolite in sorted(keys):
        group = [
            item
            for item in records
            if item["taxon"] == microbe and item["metabolite"] == metabolite
        ]
        estimates = [item["rho"] for item in group if item["status"] == "PASS"]
        positive = sum(r > 0 for r in estimates)
        negative = sum(r < 0 for r in estimates)
        signs_match = None
        if len(estimates) >= 2:
            signs_match = positive == len(estimates) or negative == len(estimates)
        summary.append(
            dict(
                taxon=microbe,
                metabolite=metabolite,
                strata=len(group),
                available=len(estimates),
                positive=positive,
                negative=negative,
                signs_match=signs_match,
                median_rho=float(np.median(estimates)) if estimates else None,
            )
        )
    return summary


def reference_shift(arm: Arm, negative: pd.DataFrame, p: Protocol) -> Record:
    panel = arm.panels["M"]
    shared = tuple(col for col in panel.names if col in negative)
    if len(shared) < 2:
        return {"status": "BLOCKED", "reason": "Insufficient overlap for a common simplex"}
    study = panel.select(shared).values
    controls = negative.loc[:, list(shared)].to_numpy(dtype=float)
    usable = np.isfinite(study).all(0) & np.isfinite(controls).all(0)
    detectable = (np.mean(study > 0, axis=0) >= p.paper.prevalence) & (
        np.mean(controls > 0, axis=0) >= p.paper.prevalence
    )
    use = usable & detectable
    names = [name for name, passed in zip(shared, use) if passed]
    if len(names) < 2:
        return {"status": "BLOCKED", "reason": "Insufficient complete detectable taxa"}
    x = within_study(pd.DataFrame(study[:, use]), p.defaults.zero_fraction).to_numpy()
    y = within_study(pd.DataFrame(controls[:, use]), p.defaults.zero_fraction).to_numpy()
    median = np.median(y, axis=0)
    lower, upper = np.quantile(y, [0.025, 0.975], axis=0)
    features = []
    for j, name in enumerate(names):
        beyond = (x[:, j] < lower[j]) | (x[:, j] > upper[j])
        features.append(
            {
                "feature": name,
                "median_contrast": float(np.median(x[:, j]) - median[j]),
                "outside_reference_fraction": float(beyond.mean()),
            }
        )
    location = float(np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)))
    return {
        "status": "PASS",
        "centroid_distance": location,
        "features": features,
        "n_study": len(x),
        "n_external": len(y),
    }


def auxiliary(arms: list[Arm], root: Path, p: Protocol) -> Record:
    paired = Reference.load(root)
    noncopd = read_table(root / "noncopd.tsv")
    if not (noncopd.pop("copd") == 0).all():
        raise ValueError("Reference includes positive or unknown COPD status")
    participants = {key for arm in arms for key in arm.keys}
    if participants.intersection(noncopd.index) or participants.intersection(paired.studies.index):
        raise ValueError("Context samples overlap evaluation arms")
    links = associations(paired, feature_pairs(root / "pairs.tsv"), p)
    differences = {arm.name: reference_shift(arm, noncopd, p) for arm in arms if "M" in arm.panels}
    return {
        "direction": links,
        "agreement": agreement(links),
        "reference_distributions": differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate contextual cohort summaries")
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p = load_protocol()
    arms, _ = read_cohorts(args.data, p.paper)
    result = auxiliary(arms, args.reference, p)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
