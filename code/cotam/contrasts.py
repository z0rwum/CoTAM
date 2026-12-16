from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .attribution import summarize_signatures
from .experiments import Run, Series
from .metrics import curves, evaluate
from .protocol import Protocol, Record, derive
from .resampling import primary_intervals
from .selection import BASELINES
from .uncertainty import (
    Observations,
    by_endpoint,
    comparison,
    fold_bootstrap,
    participant_pool,
    summarize_bootstrap,
)


@dataclass(frozen=True)
class Result:
    job: Run
    observed: Observations
    audit: Record

    def auc(self) -> float:
        return curves(self.observed.labels, self.observed.scores).areas()[0]


def distribution(numbers: list[float]) -> Record:
    if not numbers:
        return {"n": 0}
    x = np.array(numbers)
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else None
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "sd": sd,
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "sem": sd / len(x) ** 0.5 if sd is not None else None,
    }


def transport_strata(rows: list[Result]) -> Record:
    cost: dict[str, list[float]] = defaultdict(list)
    weights: dict[str, list[float]] = defaultdict(list)
    for entry in rows:
        attr = entry.job.fold.metadata()
        variant = "between" if attr["different_platform"] else "within"
        alignment = entry.audit.get("alignment", {})
        for name, plan in alignment.get("terms", {}).items():
            cost[f"{name}.{variant}.geometric"].append(plan["distance"])
            cost[f"{name}.{variant}.regularized"].append(plan["objective"])
        for key, w in alignment.get("weights", {}).items():
            if key != "C":
                weights["-".join(attr["to"]) + "." + key].append(w)
    return {
        "costs": {k: distribution(v) for k, v in cost.items()},
        "weights": {k: distribution(v) for k, v in weights.items()},
    }


def outcome_breakdown(rows: list[Result], p: Protocol) -> Record:
    by_group = by_endpoint([r.observed for r in rows])
    results = {}
    for key, folds in by_group.items():
        stats = fold_bootstrap(folds, p.paper.bootstrap, p.defaults.seed)
        aggregate = participant_pool(folds)
        results[key] = {
            "folds": len(folds),
            "unique": len(aggregate.labels),
            "macro": summarize_bootstrap(*stats),
            "pooled": evaluate(aggregate.labels, aggregate.scores, p),
        }
    return results


def transfer_table(rows: list[Result]) -> Record:
    cells = []
    targets: dict[str, list[float]] = defaultdict(list)
    sources: dict[str, list[float]] = defaultdict(list)
    for item in rows:
        metadata = item.job.fold.metadata()
        origin = "-".join(metadata["from"])
        destination = "-".join(metadata["to"])
        value = item.auc()
        targets[destination].append(value)
        sources[origin].append(value)
        cells.append(
            {
                "source": origin,
                "target": destination,
                "auroc": value,
                "platform_shift": metadata["different_platform"],
                "region_shift": metadata["different_region"],
            }
        )
    return {
        "cells": cells,
        "targets": {k: distribution(v) for k, v in targets.items()},
        "sources": {k: distribution(v) for k, v in sources.items()},
    }


def null_distribution(rows: list[Result]) -> Record:
    repeats: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        repeats[row.job.repeat].append(row.auc())
    values = [float(np.mean(v)) for v in repeats.values()]
    return {
        "permutations": distribution(values),
        "p95": float(np.quantile(values, 0.95)),
        "fold_counts": [len(v) for v in repeats.values()],
    }


def fusion_gain(groups: dict[str, list[Result]]) -> Record:
    single = ("B2", "B3")
    if not all(k in groups for k in ("cotam", *single)):
        return {}
    values = {m: {r.job.fold.key(): r.auc() for r in groups[m]} for m in ("cotam", *single)}
    common = set.intersection(*(set(record) for record in values.values()))
    gains: list[Record] = []
    for name in sorted(common):
        maximum = max(values[m][name] for m in single)
        fused = values["cotam"][name]
        gains.append(
            {"fold": name, "best_single": maximum, "fused": fused, "gain": fused - maximum}
        )
    return {"folds": gains, "gain": distribution([entry["gain"] for entry in gains])}


def matched_groups(
    first: list[Result], second: list[Result]
) -> tuple[list[Observations], list[Observations]]:
    left = {item.job.fold.key(): item.observed for item in first}
    right = {item.job.fold.key(): item.observed for item in second}
    keys = sorted(left.keys() & right.keys())
    return [left[k] for k in keys], [right[k] for k in keys]


def paired_comparisons(groups: dict[str, list[Result]], p: Protocol) -> Record:
    differences: Record = {}
    if "cotam" not in groups:
        return differences
    for method, rows in groups.items():
        if method in ("cotam", "permuted", "permuted_after"):
            continue
        a, b = matched_groups(groups["cotam"], rows)
        if not a:
            continue
        family = rows[0].job.fold.family
        internal = family.startswith(("internal", "within_")) or family in (
            "random70",
            "paired_holdout",
            "serum",
        )
        contrast = comparison(a, b, p.paper, p.defaults.seed, internal)
        contrast["matched_folds"] = len(a)
        contrast["primary"] = method == "B4" and family in (
            "loco",
            "directed",
            "internal_I",
            "internal_IV",
        )
        if not contrast["primary"]:
            contrast.pop("pooled_delong", None)
            contrast.pop("improvement", None)
            contrast.pop("parity_by_point", None)
            contrast.pop("interval_inside_margin", None)
        else:
            contrast["resampled"] = primary_intervals(a, b, p.paper, p.defaults.seed)
            for key, first in by_endpoint(a).items():
                second = by_endpoint(b)[key]
                pair = fold_bootstrap(first, p.paper.bootstrap, p.defaults.seed, second)
                contrast.setdefault("strata", {})[key] = summarize_bootstrap(*pair)
        differences["cotam_minus_" + method] = contrast
    return differences


def fold_summary(rows: list[Result], p: Protocol, seed: int) -> Record:
    observed = [r.observed for r in rows]
    point, draw = fold_bootstrap(observed, p.paper.bootstrap, seed)
    summaries = summarize_bootstrap(point, draw)
    aggregate = participant_pool(observed)
    report = {
        "macro": summaries,
        "folds": [r.job.fold.key() for r in rows],
        "participant_pooled": evaluate(aggregate.labels, aggregate.scores, p),
        "endpoints": outcome_breakdown(rows, p),
        "matrix": transfer_table(rows),
    }
    return report


def summarize(series: Series, results: list[Result], blocked: list[Record], p: Protocol) -> Record:
    grouped: dict[str, list[Result]] = defaultdict(list)
    for row in results:
        grouped[row.job.method].append(row)
    summary: Record = {
        "series": series.name,
        "expected_folds": len(series.folds),
        "methods": {},
        "blocked": blocked,
    }
    for name, records in grouped.items():
        if name in ("permuted", "permuted_after"):
            item = null_distribution(records)
        else:
            item = fold_summary(records, p, derive(series.seed, 45))
        item["complete"] = len(records) == len(series.folds) * (
            p.paper.permutations if name in ("permuted", "permuted_after") else 1
        )
        summary["methods"][name] = item
    if "cotam" in grouped:
        rows = grouped["cotam"]
        summary.update(transport_strata(rows))
        summary.update(summarize_signatures([r.audit for r in rows]))
    summary["fusion"] = fusion_gain(grouped)
    summary["contrasts"] = paired_comparisons(grouped, p)
    candidates = {
        name: item["macro"]["auroc"]["mean"]
        for name, item in summary["methods"].items()
        if name in BASELINES and item["complete"]
    }
    if candidates:
        summary["best_available_baseline"] = max(candidates, key=lambda key: candidates[key])
    return summary
