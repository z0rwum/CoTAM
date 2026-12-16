from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

Row = dict[str, Any]
Array = NDArray[np.float64]


def document(path: Path) -> Row:
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def independent_data(source: Path) -> tuple[Array, Array, tuple[str, ...]]:
    with (source / "s_MTBLS9119.txt").open(newline="") as f:
        sheet = list(csv.DictReader(f, delimiter="\t"))
    classes = {"COPD-FE": 1.0, "COPD-NE": 0.0}
    samples = [row for row in sheet if row["Factor Value[Cohort]"] in classes]
    subjects = [row["Sample Name"] for row in samples]
    labels = np.array([classes[row["Factor Value[Cohort]"]] for row in samples])
    if len(subjects) != len(set(subjects)):
        raise ValueError("Duplicate experimental sera")
    features = []
    names = []
    for polarity in ("negative", "positive"):
        files = list(source.glob(f"m_MTBLS9119_*_{polarity}_*_v2_maf.tsv"))
        if len(files) != 1:
            raise ValueError("One assignment file per polarity is required")
        with files[0].open(newline="") as handle:
            for index, entry in enumerate(csv.DictReader(handle, delimiter="\t"), 1):
                features.append([float(entry[name]) for name in subjects])
                compound = entry["metabolite_identification"]
                names.append(f"E.{polarity}.{index}.{compound}")
    return np.array(features).T, labels, tuple(names)


def reference_logratios(values: Array, training: NDArray[np.int64], fraction: float) -> Array:
    minimum = min(min(v for v in row if v > 0) / math.fsum(row) for row in values[training])
    substitute = fraction * minimum
    result = []
    for row in values:
        total = math.fsum(row)
        logs = [math.log(x / total if x else substitute) for x in row]
        average = math.fsum(logs) / len(row)
        result.append([v - average for v in logs])
    x = np.array(result)
    train = x[training]
    distances = train.std(axis=0)
    distances[distances <= np.finfo(float).eps] = 1
    return np.asarray((x - train.mean(axis=0)) / distances)


def reconstruct(structure: Row, example: Array) -> float:
    cursor = structure
    while "split_index" in cursor:
        k = int(cursor["split_feature"])
        flag = example[k] <= float(cursor["threshold"])
        cursor = cursor["left_child" if flag else "right_child"]
    return float(cursor["leaf_value"])


def trace_risk(state: Row, x: Array, y: Array) -> tuple[Array, list[float]]:
    margins = np.full(len(x), state["intercept"], dtype=float)
    loss = []
    signed = 2 * y - 1
    for stage in [None, *state["stages"]]:
        if stage is not None:
            increment = [reconstruct(stage["structure"], row) for row in x]
            margins += np.array(increment) * stage["step"]
        losses = [math.log1p(math.exp(-z * t)) for z, t in zip(margins, signed)]
        loss.append(math.fsum(losses) / len(losses))
    return margins, loss


def check_selection(fit: Row, names: tuple[str, ...], kept: tuple[str, ...], settings: Row) -> None:
    frequencies = fit["stability"]
    repeats = settings["paper"]["refits"]
    threshold = settings["paper"]["keep"]
    if len(fit["selection_counts"]) != repeats:
        raise AssertionError("Wrong number of refits")
    for value in frequencies.values():
        scaled = value * repeats
        if not 0 <= value <= 1 or abs(scaled - round(scaled)) > 1e-9:
            raise AssertionError("Invalid empirical frequency")
    selected = tuple(n for n in names if frequencies[n] >= threshold)
    if selected != kept:
        raise AssertionError("Retention disagrees with measured frequencies")


def compare_metrics(y: Array, prob: Array, metrics: Row) -> float:
    external = {
        "auroc": roc_auc_score(y, prob),
        "auprc": average_precision_score(y, prob),
        "brier": brier_score_loss(y, prob),
    }
    discrepancy = max(abs(val - metrics[key]) for key, val in external.items())
    if discrepancy > 1e-10:
        raise AssertionError("Independent discrimination or Brier comparison failed")
    return float(discrepancy)


def inspect_fold(
    path: Path,
    train: NDArray[np.int64],
    test: NDArray[np.int64],
    data: Array,
    y: Array,
    names: tuple[str, ...],
    protocol: Row,
) -> Row:
    result = document(path / "fold.json")["payload"]
    audit = result["fit"]
    probabilities = np.array(result["probabilities"])
    observed = compare_metrics(y[test], probabilities, result["metrics"])
    trials = len(audit["search"]["validation"])
    if trials != protocol["paper"]["trials"]:
        raise AssertionError("Search budget mismatch")
    basic = {
        "method": audit["method"],
        "fold": audit["fold"]["number"],
        "search_trials": trials,
        "train_n": len(train),
        "heldout_n": len(test),
        "metric_max_error": observed,
    }
    if audit["method"] == "B3":
        return basic
    snapshot = document(path / "trees.json")["state"]
    model = snapshot["fit"]
    columns = tuple(snapshot["metadata"]["columns"])
    cutoff = protocol["paper"]["prevalence"]
    keep = [
        j for j in range(data.shape[1]) if np.count_nonzero(data[train, j]) >= cutoff * len(train)
    ]
    eligible = tuple(names[k] for k in keep)
    z = reference_logratios(data[:, keep], train, protocol["defaults"]["zero_fraction"])
    if audit["method"] == "cotam":
        check_selection(audit, eligible, columns, protocol)
    elif columns != eligible:
        raise AssertionError("Unexpected changes in the unfiltered learner")
    selected = z[:, [eligible.index(name) for name in columns]]
    _, loss = trace_risk(model, selected[train], y[train])
    logit, _ = trace_risk(model, selected[test], y[test])
    error = float(np.max(abs(expit(logit) - probabilities)))
    history = np.array(model["history"])
    discrepancy = float(np.max(np.abs(history - loss)))
    if max(error, discrepancy) > 1e-10 or np.any(np.diff(loss) >= 0):
        raise AssertionError("Tree traversal or objective history mismatch")
    check = audit["alignment"]
    residual = check["terms"]["E"]["residual"]
    if residual > protocol["defaults"]["tolerance"]:
        raise AssertionError("Unbalanced serum transport")
    basic.update(
        selected=len(columns),
        trees=len(model["stages"]),
        start=loss[0],
        end=loss[-1],
        independent_probability_error=error,
        independent_loss_error=discrepancy,
        saved_reload_error=audit["reload_max_error"],
        marginal_residual=residual,
        stability_refits=len(audit.get("selection_counts", [])),
    )
    return basic


def verify(source: Path, directory: Path) -> Row:
    x, y, names = independent_data(source)
    config = document(directory / "spec.json")
    p = config["protocol"]
    seed = int(np.random.SeedSequence([p["defaults"]["seed"], 0]).generate_state(1)[0])
    outer = StratifiedKFold(n_splits=p["defaults"]["outer"], shuffle=True, random_state=seed)
    results = []
    seen = set()
    for i, (train, test) in enumerate(outer.split(x, y)):
        if seen.intersection(test) or np.intersect1d(train, test).size:
            raise AssertionError("Leakage across held-out participants")
        seen.update(test)
        for method in ("cotam", "no_stability", "B3"):
            folder = directory / "serum.serum" / f"serum.III_to_III.{i}.{method}.0"
            entry = inspect_fold(folder, train, test, x, y, names, p)
            results.append(entry)
    if len(seen) != len(y) or not any(item.get("trees", 0) >= 2 for item in results):
        raise AssertionError("Minimum training and coverage check failed")
    files = [
        *source.glob("s_MTBLS9119.txt"),
        *source.glob("a_MTBLS9119_*.txt"),
        *source.glob("m_MTBLS9119_*.tsv"),
    ]
    return {
        "dimensions": list(x.shape),
        "frequent": int(y.sum()),
        "fold_checks": results,
        "input_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)},
        "implementation_sha256": config["implementation"],
        "protocol": p,
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    outcome = verify(args.source, args.directory)
    args.destination.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
