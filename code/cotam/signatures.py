from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from .protocol import Record
from .storage import load_json, write_json


def collect_folds(directory: Path) -> list[Record]:
    summary = load_json(directory / "summary.json")
    if "cotam" not in summary["methods"]:
        raise ValueError("The comparison has no CoTAM attributions")
    records = []
    for token in summary["methods"]["cotam"]["folds"]:
        path = directory / (token + ".cotam.0") / "fold.json"
        item = load_json(path)["payload"]["fit"]
        if len(item["fold"]["to"]) != 1:
            raise ValueError("Pooled targets cannot support per-cohort directions")
        records.append(item)
    return records


def by_heldout(records: list[Record]) -> dict[str, list[Record]]:
    result: dict[str, list[Record]] = defaultdict(list)
    for entry in records:
        target = entry["fold"]["to"][0]
        result[target].append(entry)
    return dict(result)


def per_target(entries: list[Record]) -> Record:
    eligible: dict[str, list[float]] = defaultdict(list)
    effects: dict[str, list[float]] = defaultdict(list)
    importance: dict[str, list[float]] = defaultdict(list)
    interactions: dict[tuple[str, str], list[float]] = defaultdict(list)
    for entry in entries:
        for column, value in entry["stability"].items():
            if column.startswith(("M.", "E.")):
                eligible[column].append(value)
        for item in entry["attribution"]["main"]:
            feature = item["feature"]
            if feature not in eligible:
                continue
            importance[feature].append(item["mean_absolute"])
            if item["standardized_effect"] is not None:
                effects[feature].append(item["standardized_effect"])
        for pair in entry["attribution"]["taxon_metabolite"]:
            interactions[(pair["first"], pair["second"])].append(pair["mean_absolute"])
    output = {}
    for key, values in eligible.items():
        observed = effects[key]
        selected = importance[key]
        output[key] = dict(
            eligible_folds=len(values),
            retained_folds=len(selected),
            mean_selection=float(np.mean(values)),
            mean_magnitude=float(np.mean(selected)) if selected else None,
            effects_available=len(observed),
            effect=float(np.mean(observed)) if observed else None,
        )
    ordered = sorted(interactions, key=lambda key: np.mean(interactions[key]), reverse=True)
    pairs = []
    for taxon, compound in ordered:
        samples = interactions[(taxon, compound)]
        pairs.append(
            dict(
                taxon=taxon,
                metabolite=compound,
                reported_folds=len(samples),
                conditional_mean=float(np.mean(samples)),
            )
        )
    return {"folds": len(entries), "features": output, "top_pair_occurrences": pairs}


def feature_summary(cohorts: Record) -> list[Record]:
    universe = sorted({key for target in cohorts.values() for key in target["features"]})
    table = []
    for key in universe:
        measurable = []
        estimates = []
        stability = []
        for name, record in cohorts.items():
            item = record["features"].get(key)
            if item is None:
                continue
            stability.append(item["mean_selection"])
            if item["effect"] is not None:
                measurable.append(name)
                estimates.append(item["effect"])
        values = np.asarray(estimates)
        ratio = None
        signed = None
        positive = int(np.sum(values > 0))
        negative = int(np.sum(values < 0))
        if len(values) > 1:
            signed = max(positive, negative) == len(values)
            if np.min(abs(values)) > 0:
                ratio = float(np.max(abs(values)) / np.min(abs(values)))
        table.append(
            dict(
                feature=key,
                targets=measurable,
                selected_frequency=float(np.mean(stability)),
                eligible_targets=len(stability),
                positive=positive,
                negative=negative,
                comparable=len(values) > 1,
                common_sign=signed,
                mean_effect=float(values.mean()) if len(values) else None,
                absolute_ratio=ratio,
            )
        )
    return table


def target_pairs(cohorts: Record) -> list[Record]:
    summary = []
    for left, right in combinations(sorted(cohorts), 2):
        first = cohorts[left]["features"]
        second = cohorts[right]["features"]
        for block in ("M", "E"):
            common = sorted(k for k in first.keys() & second.keys() if k.startswith(block + "."))
            valid = [
                k
                for k in common
                if first[k]["effect"] is not None and second[k]["effect"] is not None
            ]
            key: Record = {
                "left": left,
                "right": right,
                "block": block,
                "eligible": len(common),
                "comparable": len(valid),
            }
            if not valid:
                key.update(status="BLOCKED", reason="No paired effects")
            else:
                a = np.array([first[k]["effect"] for k in valid])
                b = np.array([second[k]["effect"] for k in valid])
                tau = None
                if np.ptp(a) > 0 and np.ptp(b) > 0:
                    tau = float(kendalltau(a, b).statistic)
                nonzero = (a * b) != 0
                key.update(
                    status="PASS",
                    concordant=int(np.sum(a * b > 0)),
                    discordant=int(np.sum(a * b < 0)),
                    tied=int(np.sum(~nonzero)),
                    median_difference=float(np.median(b - a)),
                    rank_concordance=tau,
                )
            summary.append(key)
    return summary


def analyze_signatures(directory: Path) -> Record:
    records = collect_folds(directory)
    groups = by_heldout(records)
    targets = {name: per_target(rows) for name, rows in groups.items()}
    return {
        "cohorts": targets,
        "directions": feature_summary(targets),
        "pairs": target_pairs(targets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check directional agreement across held-out cohorts"
    )
    parser.add_argument("series", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = analyze_signatures(args.series)
    write_json(args.destination, result)


if __name__ == "__main__":
    main()
