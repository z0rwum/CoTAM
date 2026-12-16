from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .cohorts import ARMS, CLINICAL, OUTCOME, Arm, Panel, read_cohorts, read_table
from .protocol import Matrix, Protocol, Record, load_protocol
from .storage import write_json

CLASSES = {"M": {"genus", "species"}, "F": {"KEGG"}, "E": {"targeted", "untargeted"}}


@dataclass(frozen=True)
class Field:
    arm: str
    block: str
    original: str
    feature: str
    assay: str
    unit: str
    multiplier: float

    def validate(self) -> None:
        if self.arm not in ARMS or self.block not in CLASSES:
            raise ValueError("Unknown assay or cohort in feature dictionary")
        if self.assay not in CLASSES[self.block]:
            raise ValueError("Annotation and panel disagree")
        if self.arm in ("III", "IV") and self.block != "E":
            raise ValueError("Microbial panels absent in serum and plasma arms")
        if self.multiplier <= 0 or not np.isfinite(self.multiplier):
            raise ValueError("An explicit positive unit conversion is required")
        for name in (self.feature, self.original, self.unit):
            if not name.strip() or name != name.strip() or name == "key":
                raise ValueError("Invalid canonical name, column or unit")
            if any(mark in name for mark in ("\n", "\t", "\r")):
                raise ValueError("Invalid field delimiter")
        if self.block == "F" and self.multiplier != 1.0:
            raise ValueError("KEGG counts must remain in count units")


def parse_fields(path: Path) -> list[Field]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        names = set(Field.__annotations__)
        if (
            not reader.fieldnames
            or set(reader.fieldnames) != names
            or len(reader.fieldnames) != len(names)
        ):
            raise ValueError("Feature dictionary columns do not match specification")
        fields = []
        for row in reader:
            f = Field(
                row["arm"],
                row["block"],
                row["original"],
                row["feature"],
                row["assay"],
                row["unit"],
                float(row["multiplier"]),
            )
            f.validate()
            fields.append(f)
    validate_crosswalk(fields)
    return fields


def validate_crosswalk(fields: list[Field]) -> None:
    raw: set[tuple[str, str, str]] = set()
    mapped: set[tuple[str, str, str]] = set()
    scales: dict[tuple[str, str], str] = {}
    ranks: dict[str, str] = {}
    for item in fields:
        left = (item.arm, item.block, item.original)
        right = (item.arm, item.block, item.feature)
        if left in raw or right in mapped:
            raise ValueError("Ambiguous within-cohort feature mapping")
        raw.add(left)
        mapped.add(right)
        identity = (item.block, item.feature)
        if scales.setdefault(identity, item.unit) != item.unit:
            raise ValueError("Incompatible canonical units")
        if item.block == "M" and ranks.setdefault(item.feature, item.assay) != item.assay:
            raise ValueError("Genus and species cannot be silently merged")
    required = {(name, "E") for name in ARMS} | {("I", "M"), ("II", "M")}
    covered = {(arm, tag) for arm, tag, _ in raw}
    if not required <= covered:
        raise ValueError("No dictionary for a required panel")


def standard_table(path: Path, features: list[Field]) -> pd.DataFrame:
    frame = read_table(path)
    allowed = {f.original for f in features}
    if set(frame.columns) != allowed:
        raise ValueError("Supply a mapping for every assay column")
    series = {}
    for f in features:
        values = frame[f.original].to_numpy(dtype=float)
        if np.isinf(values).any() or np.any(values < 0):
            raise ValueError("Assays need nonnegative untransformed measurements")
        observed = values[np.isfinite(values)]
        if f.block == "F" and np.any(np.floor(observed) != observed):
            raise ValueError("Fractional KEGG read count")
        series[f.feature] = values * f.multiplier
    return pd.DataFrame(series, index=frame.index)


def missingness_by_assay(arm: Arm, dictionary: list[Field]) -> Record:
    groups: dict[str, list[str]] = defaultdict(list)
    for field in dictionary:
        if field.arm == arm.name:
            groups[field.assay].append(field.feature)
    result: Record = {}
    for block, panel in arm.panels.items():
        if block in ("C", "M", "F"):
            result[block] = panel.missing()
        else:
            for kind in sorted(CLASSES["E"]):
                if groups[kind]:
                    result[kind] = panel.select(tuple(groups[kind])).missing()
                else:
                    result[kind] = None
    return result


def distribution(x: Matrix) -> Record:
    usable = x[np.isfinite(x)]
    if not usable.size:
        return {"n": 0}
    low, q1, median, q3, high = np.quantile(usable, [0, 0.25, 0.5, 0.75, 1])
    return dict(
        n=int(usable.size),
        minimum=float(low),
        q1=float(q1),
        median=float(median),
        q3=float(q3),
        maximum=float(high),
    )


def assay_diagnostics(panel: Panel, prevalence: float) -> Record:
    x = panel.values
    observed = np.isfinite(x)
    positive = x > 0
    totals = np.nansum(x, axis=1)
    detection = positive.mean(axis=0)
    cells = observed.sum(axis=0)
    present = detection >= prevalence
    empty_rows = np.count_nonzero(~positive[:, present].any(axis=1))
    constant = 0
    for j in np.flatnonzero(cells):
        column = x[observed[:, j], j]
        constant += int(np.ptp(column) == 0)
    return {
        "detected": distribution(detection),
        "row_totals": distribution(totals),
        "missing_fraction": distribution(np.mean(~observed, axis=0)),
        "absent_columns": int((cells == 0).sum()),
        "unchanged": constant,
        "rows_without_detectable_features": int(empty_rows),
        "passed": int(present.sum()),
        "assayed": x.shape[1],
        "loss_fraction": float(1 - present.mean()),
        "zero_fraction": float(np.mean(x == 0)),
    }


def overlap(arms: list[Arm], tag: str, cutoff: float) -> Record:
    full: dict[str, set[str]] = {}
    eligible: dict[str, set[str]] = {}
    for arm in arms:
        if tag not in arm.panels:
            continue
        panel = arm.panels[tag]
        full[arm.name] = set(panel.names)
        observed = np.sum(panel.values > 0, axis=0)
        eligible[arm.name] = {
            name for name, count in zip(panel.names, observed) if count >= len(arm.keys) * cutoff
        }
    if not full:
        return {"status": "BLOCKED", "reason": "Panel absent from all cohorts"}
    union = set.union(*full.values())
    combined = set.intersection(*eligible.values())
    rows = []
    for left, right in combinations(full, 2):
        common = full[left] & full[right]
        both = eligible[left] & eligible[right]
        either = eligible[left] | eligible[right]
        rows.append(
            {
                "first": left,
                "second": right,
                "available": len(common),
                "shared": len(both),
                "jaccard": len(both) / len(either) if either else None,
                "first_only": len(eligible[left] - eligible[right]),
                "second_only": len(eligible[right] - eligible[left]),
            }
        )
    support = Counter(sum(name in x for x in eligible.values()) for name in union)
    return {
        "cohorts": list(full),
        "union": len(union),
        "joint_detection": len(combined),
        "number_of_arms_detecting_feature": dict(support),
        "pairs": rows,
    }


def denominators(arms: list[Arm], flow: Record) -> Record:
    entered = sum(flow[a.name]["enrolled"] for a in arms)
    cases = sum(flow[a.name]["copd"] for a in arms)
    eligible = sum(len(a.labels) for a in arms)
    exacerbation = sum(len(a.labels) for a in arms if a.name in ("III", "IV"))
    excluded = entered - eligible
    by_endpoint: Record = {}
    for a in arms:
        group = by_endpoint.setdefault(OUTCOME[a.name], {"n": 0, "positive": 0})
        group["n"] += len(a.labels)
        group["positive"] += int(a.labels.sum())
    return dict(
        enrolled=entered,
        copd=cases,
        eligible=eligible,
        excluded=excluded,
        exacerbation_related=exacerbation,
        by_endpoint=by_endpoint,
    )


def validate_folds(arms: list[Arm], p: Protocol) -> Record:
    eligibility = {}
    for arm in arms:
        positives = int(np.sum(arm.labels))
        negatives = len(arm.labels) - positives
        smallest = min(positives, negatives)
        largest_test = int(np.ceil(smallest / p.defaults.outer))
        can_nest = smallest >= p.defaults.outer and smallest - largest_test >= p.defaults.inner
        can_sample = True
        for count in (positives, negatives):
            if round(p.paper.fraction * count) < 1:
                can_sample = False
        eligibility[arm.name] = dict(
            positives=positives,
            negatives=negatives,
            nested_possible=can_nest,
            subsample_support=can_sample,
            minimum_training_class=smallest - largest_test,
        )
    return eligibility


def inspect(arms: list[Arm], flow: Record, dictionary: list[Field], p: Protocol) -> Record:
    assays: Record = {}
    for arm in arms:
        blocks = {}
        for tag, panel in arm.panels.items():
            if tag != "C":
                blocks[tag] = assay_diagnostics(panel, p.paper.prevalence)
        assays[arm.name] = {"by_block": blocks, "missing": missingness_by_assay(arm, dictionary)}
    detection = {tag: overlap(arms, tag, p.paper.prevalence) for tag in CLASSES}
    statistics = denominators(arms, flow)
    return {
        "flow": flow,
        "assays": assays,
        "intersection": detection,
        "denominators": statistics,
        "split_support": validate_folds(arms, p),
    }


def sanitize_phenotypes(path: Path, key: str) -> pd.DataFrame:
    frame = read_table(path)
    columns = ["qc", "copd", "region", "platform", *CLINICAL]
    if key in ("III", "IV"):
        columns.append(OUTCOME[key])
    if key == "IV":
        columns.append("followup_days")
    selected = frame.loc[:, columns].copy()
    for clinical in ("age", "bmi", "pack_years", "fev1_percent"):
        if np.any(selected[clinical] < 0):
            raise ValueError("Clinical value outside nonnegative domain")
    for name in ("ics", "sex", "copd", "qc"):
        if not selected[name].dropna().isin([0, 1]).all():
            raise ValueError("Invalid indicator in phenotype table")
    return selected


def canonicalize(source: Path, destination: Path, p: Protocol) -> Record:
    if destination.exists():
        raise FileExistsError("Choose a new intake directory")
    fields = parse_fields(source / "dictionary.tsv")
    panels: dict[tuple[str, str], list[Field]] = defaultdict(list)
    for entry in fields:
        panels[(entry.arm, entry.block)].append(entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as location:
        temp = Path(location)
        for arm in ARMS:
            raw = source / arm
            output = temp / arm
            output.mkdir()
            clinical = sanitize_phenotypes(raw / "phenotypes.tsv", arm)
            clinical.to_csv(output / "phenotypes.tsv", sep="\t")
            for block in CLASSES:
                filespec = raw / f"{block}.tsv"
                mapped = panels.get((arm, block))
                if not mapped:
                    if filespec.is_file():
                        raise ValueError("Undeclared assay file")
                    continue
                features = standard_table(filespec, mapped)
                features.to_csv(output / filespec.name, sep="\t")
        arms, flow = read_cohorts(temp, p.paper)
        report = inspect(arms, flow, fields, p)
        hashes = {
            file.relative_to(temp).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in temp.glob("*/*.tsv")
        }
        report["sha256"] = hashes
        write_json(temp / "quality.json", report)
        os.replace(temp, destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check assay dictionary, join keys and available panels"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    canonicalize(args.source, args.destination, load_protocol())


if __name__ == "__main__":
    main()
