from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .protocol import Record


def read(path: Path) -> Record:
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON mapping")
    return obj


def fingerprint(data: Record) -> str:
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def require(test: Any, issue: str) -> None:
    if not test:
        raise AssertionError(issue)


def close(first: float, second: float, issue: str) -> None:
    require(np.isfinite([first, second]).all() and abs(first - second) <= 1e-9, issue)


def review_bins(metrics: Record) -> None:
    n = metrics["n"]
    cases = metrics["positive"]
    total = 0
    events = 0.0
    error = 0.0
    previous = 0.0
    for row in metrics["bins"]:
        count = row["n"]
        close(row["left"], previous, "Gap between calibration bins")
        previous = row["right"]
        if not count:
            continue
        require(
            row["left"] <= row["mean"] + 1e-12 <= row["right"] + 2e-12, "Score outside assigned bin"
        )
        require(0 <= row["observed"] <= 1, "Non-probability event rate")
        events += count * row["observed"]
        total += count
        error += abs(row["observed"] - row["mean"]) * count
    close(previous, 1.0, "Missing upper calibration endpoint")
    close(events, cases, "Event count inconsistent with bin summaries")
    close(total, n, "Calibration bins lost subjects")
    close(error / n, metrics["ece"], "ECE inconsistent with bins")


def review_thresholds(metrics: Record, probabilities: list[float], rules: Record) -> None:
    previous = 1.0
    tp = 0
    fp = 0
    for point in reversed(metrics["decision"]):
        t = point["threshold"]
        require(t < previous, "Threshold grid not strictly ordered")
        previous = t
        require(point["tp"] >= tp and point["fp"] >= fp, "Nonmonotone classification counts")
        tp = point["tp"]
        fp = point["fp"]
        require(tp + point["fn"] == metrics["positive"], "Positive denominator changed")
        n = metrics["n"]
        require(tp + fp + point["fn"] + point["tn"] == n, "Decision cells dropped participants")
        require(
            tp + fp == sum(value >= t for value in probabilities),
            "Decision cutoff disagrees with scores",
        )
        close((tp * (1 - t) - fp * t) / (n * (1 - t)), point["net_benefit"], "Net benefit mismatch")
        close(point["per_100"], 100 * point["net_benefit"], "Unexpected net benefit scale")
        close(
            point["treat_all"],
            (metrics["positive"] / n - t) / (1 - t),
            "Treat-all calculation mismatch",
        )
        close(point["treat_none"], 0.0, "Treat-none calculation mismatch")
        close(point["missed_fraction"], 1 - tp / metrics["positive"], "Wrong missed-event fraction")
        close(
            point["false_alarm_fraction"],
            fp / (n - metrics["positive"]),
            "Wrong false alarm fraction",
        )
    actual = [point["threshold"] for point in metrics["operating"]]
    require(actual == sorted(rules["operating_points"]), "Operating points omitted")


def review_curves(metrics: Record) -> None:
    trace = metrics["curves"]
    x = np.array(trace["false_positive_rate"])
    y = np.array(trace["sensitivity"])
    precision = np.array(trace["precision"])
    require(np.all(np.diff(trace["threshold"]) < 0), "Threshold ties not grouped")
    require(np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0), "Nonmonotone ROC")
    close(x[-1], 1.0, "Incomplete ROC endpoint")
    close(y[-1], 1.0, "Incomplete recall")
    area = 0.0
    ap = 0.0
    px = 0.0
    py = 0.0
    for x1, y1, q in zip(x, y, precision):
        area += (x1 - px) * (py + y1) * 0.5
        ap += (y1 - py) * q
        px, py = x1, y1
    close(area, metrics["auroc"], "ROC area does not agree with curve")
    close(ap, metrics["auprc"], "Precision-recall area does not agree with curve")


def review_search(audit: Record, rules: Record) -> None:
    choices = audit.get("parameters", []) if audit["method"] == "multiple" else [audit["search"]]
    for search in choices:
        risks = search["validation"]
        require(len(risks) == rules["trials"], "Incorrect randomized search budget")
        require(np.isfinite(risks).all(), "Nonfinite validation loss")
        close(risks[search["winner"]], min(risks), "Nonminimal held-out risk selected")
        gamma = search["validation_gamma"]
        if gamma:
            close(
                float(np.median(gamma)), search["parameters"]["gamma"], "Incorrect fitted entropy"
            )


def review_plan(audit: Record, config: Record) -> None:
    model = audit["alignment"]
    weights = model["weights"]
    close(
        sum(v for k, v in weights.items() if k in ("M", "E")), 1.0, "Omic fusion is off the simplex"
    )
    require(min(weights.values()) >= 0, "Negative fusion weight")
    if "C" in weights:
        close(weights["C"], 1.0, "Clinical block reweighted")
    for record in model["terms"].values():
        require(record["distance"] >= 0, "Negative squared distance")
        require(record["residual"] <= config["defaults"]["tolerance"], "Plan failed to balance")
        expected = record["distance"] + model["gamma"] * record["entropy"]
        close(record["objective"], expected, "Incorrect entropic term")
    if audit["method"] == "fixed" and all(k in weights for k in ("M", "E")):
        close(weights["M"], 0.5, "Nonuniform fixed fusion")
    if audit["method"] == "no_transport":
        require(not model["terms"], "Transport was active in the wrong ablation")
    if audit["method"] == "no_clinical":
        require("C" not in weights, "Clinical panel unexpectedly present")
    if audit["method"] == "uncoupled":
        require(len(model["decisions"]) == 1, "Unexpected adaptive marginal step")
    if len(model["terms"]) == 2 and audit["method"] != "fixed":
        h = audit["search"]["parameters"]
        difference = model["terms"]["E"]["objective"] - model["terms"]["M"]["objective"]
        expected = float(np.exp(-np.logaddexp(0, -difference / h["temperature"])))
        close(weights["M"], expected, "Fusion not consistent with measured drift")


def review_trees(path: Path, audit: Record, rules: Record) -> None:
    archive = read(path)
    state = archive["state"]
    require(fingerprint(state) == archive["sha256"], "State checksum mismatch")
    fit = state["fit"]
    metadata = state["metadata"]
    names = metadata["columns"]
    require(fit["width"] == len(names) == len(set(names)), "Saved feature list mismatch")
    require(fit["seed"] == audit["seed"], "Saved seed mismatch")
    require(len(fit["stages"]) == audit["alignment"]["stages"], "Tree count mismatch")
    require(fit["history"] == audit["alignment"]["loss"], "Loss history mismatch")
    require(len(fit["history"]) == 1 + len(fit["stages"]), "Missing stage loss")
    require(np.all(np.diff(fit["history"]) < 0), "Step failed to reduce loss")
    for stage in fit["stages"]:
        require(0 < abs(stage["step"]) < np.inf, "Degenerate update")
        close(sum(stage["fractions"]), 1.0, "Gain accounting changed")
        require(
            all(0 <= col < len(names) for col in stage["columns"]), "Tree refers to unknown feature"
        )
    if "stability" in audit:
        frequencies = audit["stability"]
        require(len(audit["selection_counts"]) == rules["refits"], "Wrong stability budget")
        for name in names:
            if not name.startswith("C."):
                require(frequencies[name] >= rules["keep"], "Unstable feature was kept")
        for value in frequencies.values():
            actual = value * rules["refits"]
            close(actual, round(actual), "Impossible empirical frequency")


def review_fold(directory: Path, rules: Record) -> Record:
    wrapper = read(directory / "fold.json")
    data = wrapper["payload"]
    require(wrapper["checksum"] == fingerprint(data), "Fold checksum mismatch")
    scores = data["probabilities"]
    fit = data["fit"]
    metrics = data["metrics"]
    require(len(scores) == metrics["n"] == fit["fold"]["test_n"], "Held-out row count mismatch")
    require(all(0 <= s <= 1 for s in scores), "Invalid held-out score")
    review_bins(metrics)
    review_thresholds(metrics, scores, rules["paper"])
    review_curves(metrics)
    review_search(fit, rules["paper"])
    if "alignment" in fit:
        review_plan(fit, rules)
    if "reload_max_error" in fit:
        close(fit["reload_max_error"], 0.0, "Reload difference")
        review_trees(directory / "trees.json", fit, rules["paper"])
    return {
        "method": fit["method"],
        "fold": fit["fold"]["key"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "brier": metrics["brier"],
    }


def review_series(directory: Path, rules: Record) -> Record:
    summary = read(directory / "summary.json")
    totals: Counter[str] = Counter()
    flat = {}
    for path in sorted(directory.glob("*/fold.json")):
        record = review_fold(path.parent, rules)
        flat[path.parent.name] = record
        totals[record["method"]] += 1
    require(set(totals) == set(summary["methods"]), "Unaccounted method")
    for name, model in summary["methods"].items():
        if "permutations" in model:
            count = rules["paper"]["permutations"]
            require(model["permutations"]["n"] == count, "Incorrect permutation count")
            require(sum(model["fold_counts"]) == totals[name], "Unmatched permutation records")
            continue
        rows = [flat[f"{k}.{name}.0"] for k in model["folds"]]
        require(len(rows) == totals[name], "Unaccounted folds")
        for field in ("auroc", "auprc", "brier"):
            expected = sum(row[field] for row in rows) / len(rows)
            macro = model["macro"][field]
            close(expected, macro["mean"], "Incorrect fold weighting")
            for measured, stored in zip(rows, macro["folds"], strict=True):
                close(measured[field], stored["value"], "Per-fold score mismatch")
            require(macro["interval"][0] <= macro["interval"][1], "Reversed confidence bounds")
    return dict(series=summary["series"], checked=len(flat), blocked=len(summary["blocked"]))


def review(directory: Path) -> Record:
    spec = read(directory / "spec.json")
    index = read(directory / "index.json")
    checked = [review_series(directory / name, spec["protocol"]) for name in index["experiments"]]
    for table, details in index["tables"].items():
        frame = pd.read_csv(directory / "tables" / (table + ".tsv"), sep="\t")
        require(frame.columns.tolist() == details["columns"], "Table headers changed")
        require(len(frame) == details["rows"], "Table length changed")
    if not sum(entry["checked"] for entry in checked):
        return {"status": "BLOCKED", "reason": "No completed fits"}
    return {"status": "PASS", "series": checked, "tables": len(index["tables"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit fitted studies without refitting")
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = review(args.directory)
    args.destination.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
