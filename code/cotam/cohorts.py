from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import Indices, Mask, Matrix, Record, Reported

ARMS = ("I", "II", "III", "IV")
CLINICAL = ("age", "sex", "pack_years", "fev1_percent", "gold", "bmi", "ics")
OUTCOME = {"I": "copd", "II": "copd", "III": "frequent", "IV": "event_365"}
BLOCKS = ("M", "F", "E", "C")


@dataclass(frozen=True)
class Panel:
    values: Matrix
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != len(self.names):
            raise ValueError("Panel dimensions disagree with annotations")
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Panel needs distinct feature names")
        if np.isinf(self.values).any():
            raise ValueError("Infinite measurements")

    def rows(self, indices: Indices) -> Panel:
        return Panel(self.values[indices], self.names)

    def select(self, names: tuple[str, ...]) -> Panel:
        lookup = {name: i for i, name in enumerate(self.names)}
        return Panel(self.values[:, [lookup[n] for n in names]], names)

    def missing(self) -> Record:
        rates = np.mean(np.isnan(self.values), axis=0)
        q1, med, q3 = np.quantile(rates, [0.25, 0.5, 0.75])
        return dict(
            width=len(self.names),
            q1=float(q1),
            median=float(med),
            q3=float(q3),
            absent=int(np.sum(rates == 1)),
        )


@dataclass(frozen=True)
class Arm:
    name: str
    keys: tuple[str, ...]
    panels: dict[str, Panel]
    labels: Matrix
    region: str
    platform: str

    def __post_init__(self) -> None:
        if self.name not in ARMS or not self.platform or not self.region:
            raise ValueError("Unknown cohort or missing stratum")
        if len(set(self.keys)) != len(self.keys) or not all(self.keys):
            raise ValueError("Duplicate or absent subject key")
        if self.labels.shape != (len(self.keys),) or not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Endpoint must be binary and complete")
        if not self.panels.keys() <= set(BLOCKS):
            raise ValueError("Unknown feature block")
        for tag, panel in self.panels.items():
            if panel.values.shape[0] != len(self.keys):
                raise ValueError("Measurement count disagrees with phenotype")
            if tag != "C" and np.any(panel.values < 0):
                raise ValueError("Omic features must be nonnegative")
            if tag == "C" and not np.isfinite(panel.values).all():
                raise ValueError("Incomplete clinical row")

    def subset(self, rows: Indices) -> Arm:
        return replace(
            self,
            keys=tuple(self.keys[i] for i in rows),
            panels={k: v.rows(rows) for k, v in self.panels.items()},
            labels=self.labels[rows],
        )

    def summary(self) -> Record:
        return dict(
            n=len(self.keys),
            events=int(self.labels.sum()),
            endpoint=OUTCOME[self.name],
            prevalence=float(self.labels.mean()),
            blocks={k: v.missing() for k, v in self.panels.items()},
        )


def no_overlap(arms: list[Arm]) -> None:
    seen: set[str] = set()
    for a in arms:
        if seen.intersection(a.keys):
            raise ValueError("Participant belongs to multiple partitions")
        seen.update(a.keys)


def read_table(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        fields = next(reader, [])
        if not fields or fields[0] != "key" or any(not f.strip() for f in fields):
            raise ValueError("Expected key first and named columns")
        if len(set(fields)) != len(fields):
            raise ValueError("Repeated column header")
        if any(len(row) != len(fields) for row in reader):
            raise ValueError("Ragged input table")
    table = pd.read_csv(path, sep="\t", dtype={"key": str}, index_col=False)
    if table["key"].isna().any() or table["key"].duplicated().any():
        raise ValueError("Subject keys must be present and unique")
    return table.set_index("key")


def binary(values: Matrix, allow_na: bool = False) -> None:
    ok = np.isin(values, [0, 1])
    if allow_na:
        ok |= np.isnan(values)
    if not ok.all():
        raise ValueError("Binary field contains another category")


def eligibility(frame: pd.DataFrame, arm: str, rules: Reported) -> tuple[Mask, Record]:
    quality = frame["qc"].to_numpy(dtype=float)
    copd = frame["copd"].to_numpy(dtype=float)
    binary(quality)
    binary(copd)
    clinical = frame.loc[:, list(CLINICAL)].to_numpy(dtype=float)
    complete = np.isfinite(clinical).all(axis=1)
    endpoint = frame[OUTCOME[arm]].to_numpy(dtype=float)
    binary(endpoint, True)
    masks: dict[str, Mask] = {"quality": quality == 1, "clinical": complete}
    if arm in ("III", "IV"):
        masks["disease"] = copd == 1
    if arm == "IV":
        days = frame["followup_days"].to_numpy(dtype=float)
        masks["followup"] = np.isfinite(days) & (days >= rules.followup)
    masks["endpoint"] = np.isfinite(endpoint)
    eligible = np.ones(len(frame), bool)
    counts: Record = {"enrolled": len(frame), "copd": int(copd.sum())}
    for reason, condition in masks.items():
        counts["excluded_" + reason] = int(np.sum(eligible & ~condition))
        eligible &= condition
    counts["included"] = int(eligible.sum())
    counts["events"] = int(endpoint[eligible].sum())
    return eligible, counts


def describe_clinical(frame: pd.DataFrame) -> Record:
    result: Record = {}
    for name in CLINICAL:
        v = frame[name].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            result[name] = None
        elif name in ("ics", "sex"):
            binary(v)
            result[name] = {"count": int(v.sum()), "fraction": float(v.mean())}
        else:
            result[name] = {
                "mean": float(v.mean()),
                "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            }
            if name == "pack_years":
                result["never_smokers"] = int((v == 0).sum())
            if name == "gold":
                result["advanced"] = int(np.isin(v, [3, 4]).sum())
    return result


def load_arm(root: Path, name: str, rules: Reported) -> tuple[Arm, Record, set[str]]:
    home = root / name
    frame = read_table(home / "phenotypes.tsv")
    keep, counts = eligibility(frame, name, rules)
    counts["clinical"] = describe_clinical(frame)
    valid = frame.iloc[np.flatnonzero(keep)]
    if valid.empty:
        raise ValueError("No eligible subjects")
    panels = {"C": Panel(valid.loc[:, list(CLINICAL)].to_numpy(dtype=float), CLINICAL)}
    for tag in ("M", "F", "E"):
        path = home / (tag + ".tsv")
        if not path.is_file():
            if tag == "E" or (name in ("I", "II") and tag == "M"):
                raise ValueError(f"Missing required measurements for {name} {tag}")
            continue
        if name in ("III", "IV") and tag != "E":
            raise ValueError("S5 only supports metabolomics for these cohorts")
        raw = read_table(path)
        if len(raw.index.difference(frame.index)) or len(valid.index.difference(raw.index)):
            raise ValueError("Unmatched phenotype and assay keys")
        data = raw.loc[valid.index]
        panels[tag] = Panel(data.to_numpy(dtype=float), tuple(data.columns))
    strata = []
    for col in ("region", "platform"):
        if frame[col].isna().any() or frame[col].nunique() != 1:
            raise ValueError("Each arm needs one declared region and one platform family")
        strata.append(str(frame[col].iloc[0]))
    arm = Arm(name, tuple(valid.index), panels, valid[OUTCOME[name]].to_numpy(dtype=float), *strata)
    counts["eligible"] = arm.summary()
    return arm, counts, set(frame.index)


def read_cohorts(root: Path, rules: Reported) -> tuple[list[Arm], Record]:
    arms = []
    flow: Record = {}
    seen: set[str] = set()
    for key in ARMS:
        arm, details, ids = load_arm(root, key, rules)
        if seen & ids:
            raise ValueError("Duplicate participant at enrolment")
        seen.update(ids)
        arms.append(arm)
        flow[key] = details
    return arms, flow
