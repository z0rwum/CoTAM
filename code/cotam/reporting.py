from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .protocol import Record
from .storage import load_json


class Tables:
    def __init__(self) -> None:
        self.rows: dict[str, list[Record]] = defaultdict(list)

    def append(self, name: str, dimensions: Record, values: Record) -> None:
        if dimensions.keys() & values.keys():
            raise ValueError("An analysis dimension would be overwritten")
        record = {**dimensions, **values}
        if any(isinstance(v, (dict, list, tuple)) for v in record.values()):
            raise ValueError("Table cells must be scalar")
        self.rows[name].append(record)

    def write(self, root: Path) -> Record:
        catalog: Record = {}
        root.mkdir(parents=True, exist_ok=True)
        for name, records in self.rows.items():
            columns = list(dict.fromkeys(field for item in records for field in item))
            destination = root / (name + ".tsv")
            with destination.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
                writer.writeheader()
                writer.writerows(records)
            catalog[name] = {"rows": len(records), "columns": columns}
        return catalog


def estimates(results: Record) -> Record:
    row: Record = {}
    for name in ("auroc", "auprc", "brier"):
        summary = results[name]
        row[name] = summary["mean"]
        row[name + "_low"], row[name + "_high"] = summary["interval"]
        row[name + "_sem"] = summary["sem"]
    return row


def calibration_tables(tables: Tables, index: Record, metrics: Record) -> None:
    cal = metrics["calibration"]
    record = {
        "n": metrics["n"],
        "events": metrics["positive"],
        "slope": cal["slope"],
        "intercept": cal["intercept"],
        "status": cal["status"],
        "ece": metrics["ece"],
        "pooled_brier": metrics["brier"],
        "pooled_auroc": metrics["auroc"],
    }
    tables.append("calibration", index, record)
    for item in metrics["bins"]:
        tables.append("reliability", index, item)
    if cal["status"] == "PASS":
        for x, y in zip(cal["grid"], cal["implied"]):
            tables.append("implied_calibration", index, {"score": x, "observed_fit": y})
    for row in metrics["decision"]:
        tables.append("decision", index, row)
    for point in metrics["operating"]:
        tables.append("operating", index, point)


def model_tables(tables: Tables, series: Record) -> None:
    for name, row in series["methods"].items():
        keys = {"analysis": series["series"], "method": name}
        if "permutations" in row:
            tables.append("negative_controls", keys, {**row["permutations"], "p95": row["p95"]})
            continue
        main = estimates(row["macro"])
        main.update(folds=len(row["folds"]), complete=row["complete"])
        tables.append("discrimination", keys, main)
        calibration_tables(tables, keys, row["participant_pooled"])
        for label, stratum in row["endpoints"].items():
            block = estimates(stratum["macro"])
            block.update(participants=stratum["unique"], folds=stratum["folds"])
            tables.append("outcomes", {**keys, "endpoint": label}, block)
        for i, cell in enumerate(row["matrix"]["cells"]):
            summary = row["macro"]["auroc"]["folds"][i]
            lo, hi = summary["interval"]
            row_index = {**keys, "fold": row["folds"][i]}
            tables.append("transfer", row_index, {**cell, "lower": lo, "upper": hi})
        for direction in ("targets", "sources"):
            for cohort, stats in row["matrix"][direction].items():
                tables.append("direction", keys, {"cohort": cohort, "grouping": direction, **stats})


def feature_tables(tables: Tables, series: Record) -> None:
    key = {"analysis": series["series"]}
    for feature in series.get("signatures", []):
        tables.append("signature", key, feature)
    for name, record in series.get("weights", {}).items():
        arm, tag = name.split(".")
        tables.append("fusion_weights", key, {"target": arm, "block": tag, **record})
    for name, info in series.get("costs", {}).items():
        tag, platform, measure = name.split(".")
        tables.append(
            "transport", key, {"platform": platform, "block": tag, "measure": measure, **info}
        )
    for row in series.get("fusion", {}).get("folds", []):
        tables.append("fusion_gain", key, row)


def contrast_tables(tables: Tables, series: Record) -> None:
    for pair, contrast in series["contrasts"].items():
        keys = {"analysis": series["series"], "contrast": pair}
        row = estimates(contrast)
        row.update(matched=contrast["matched_folds"], primary=contrast["primary"])
        for field in ("parity_by_point", "interval_inside_margin", "improvement"):
            if field in contrast:
                row[field] = contrast[field]
        tables.append("paired_differences", keys, row)
        if "pooled_delong" in contrast:
            tables.append("paired_delong", keys, contrast["pooled_delong"])
        for endpoint, stratum in contrast.get("strata", {}).items():
            tables.append(
                "endpoint_differences", {**keys, "endpoint": endpoint}, estimates(stratum)
            )


def fit_tables(tables: Tables, folder: Path, series: Record) -> None:
    directory = folder / series["series"]
    for method, record in series["methods"].items():
        for fold in record.get("folds", []):
            saved = load_json(directory / f"{fold}.{method}.0" / "fold.json")["payload"]
            fit = saved["fit"]
            keys = {"analysis": series["series"], "method": method, "fold": fold}
            elapsed = fit.get("timings", {})
            tables.append(
                "runtime",
                keys,
                {
                    "elapsed": fit["elapsed_seconds"],
                    "peak_process_bytes": fit["process_peak_bytes"],
                    **elapsed,
                },
            )
            scores = saved["metrics"]
            for row in scores["operating"]:
                tables.append("fold_decisions", keys, row)
            for arm, counts in fit.get("feature_counts", {}).items():
                for block, data in counts.items():
                    tables.append("filtering", {**keys, "arm": arm, "block": block}, data)
            for point in fit.get("alignment", {}).get("decisions", []):
                tables.append("alignment_search", keys, point)
            for cutoff, counts in fit.get("thresholds", {}).items():
                tables.append("retention", keys, {"threshold": cutoff, **counts})
            for pair in fit.get("attribution", {}).get("taxon_metabolite", []):
                tables.append("interactions", keys, pair)
            for entry in fit.get("attribution", {}).get("main", []):
                rate = fit.get("stability", {}).get(entry["feature"])
                tables.append("attributions", keys, {**entry, "selection": rate})


def transfer_losses(tables: Tables) -> None:
    values = tables.rows.get("discrimination", [])
    for row in values:
        parts = row["analysis"].split(".")
        if parts[-1] not in ("loco", "directed") or not row["complete"]:
            continue
        for reference in values:
            other = reference["analysis"].split(".")
            if parts[:-1] != other[:-1] or not other[-1].startswith("internal"):
                continue
            if reference["method"] != row["method"] or not reference["complete"]:
                continue
            loss = reference["auroc"] - row["auroc"]
            keys = {
                "analysis": row["analysis"],
                "reference": reference["analysis"],
                "method": row["method"],
            }
            tables.append(
                "transfer_loss", keys, {"decrease": loss, "percentage_points": 100 * loss}
            )


def learning_curve(tables: Tables) -> None:
    for row in tables.rows.get("discrimination", []):
        parts = row["analysis"].split(".")
        condition = parts[0]
        if condition.startswith(("size_", "prevalence_")):
            variable, value = condition.split("_")
            axis = float(value)
        elif condition == "noise":
            variable = condition
            axis = float(parts[-1])
        else:
            continue
        keys = {"variable": variable, "level": axis, "method": row["method"], "design": parts[1]}
        tables.append(
            "sensitivity",
            keys,
            {
                "estimate": row["auroc"],
                "low": row["auroc_low"],
                "high": row["auroc_high"],
                "complete": row["complete"],
            },
        )


def selection_groups(tables: Tables) -> None:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in tables.rows.get("signature", []):
        effect = row["average_effect"]
        if effect is not None:
            key = row["analysis"], row["name"].split(".", 1)[0]
            groups[key].append(abs(effect))
    for (analysis, group), effects in groups.items():
        n = len(effects)
        mean = float(np.mean(effects))
        sem = float(np.std(effects, ddof=1) / np.sqrt(n)) if n > 1 else None
        tables.append(
            "block_effects",
            {"analysis": analysis, "block": group},
            {"count": n, "mean_absolute": mean, "sem": sem},
        )


def export_tables(folder: Path, series: list[Record]) -> Record:
    tables = Tables()
    for study in series:
        model_tables(tables, study)
        feature_tables(tables, study)
        contrast_tables(tables, study)
        fit_tables(tables, folder, study)
    transfer_losses(tables)
    learning_curve(tables)
    selection_groups(tables)
    return tables.write(folder / "tables")
