from __future__ import annotations

import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .assays import compound_names, subject
from .cohorts import Arm, Panel
from .protocol import Record


def sequence_inventory(path: Path) -> Record:
    runs: set[str] = set()
    counts: Counter[str] = Counter()
    bases: Counter[str] = Counter()
    reads: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["study_accession"] != "PRJNA562766":
                raise ValueError("Unexpected sequence study")
            accession = row["run_accession"]
            if accession in runs or not accession:
                raise ValueError("Missing or duplicate sequence run")
            runs.add(accession)
            strategy = row["library_strategy"]
            if strategy != "WGS":
                excluded[strategy] += 1
                continue
            instrument = row["instrument_model"]
            n = int(row["read_count"])
            b = int(row["base_count"])
            if n <= 0 or b < n:
                raise ValueError("Invalid sequence yield")
            counts[instrument] += 1
            bases[instrument] += b
            reads[instrument] += n
    if not counts:
        raise ValueError("No shotgun runs")
    return dict(
        runs=len(runs),
        excluded=dict(excluded),
        shotgun=dict(counts),
        bases=dict(bases),
        reads=dict(reads),
    )


def assay_names(root: Path, mode: str, samples: list[str]) -> tuple[list[str], Path]:
    stem = f"MTBLS9119_LC-MS_{mode}_reverse-phase_metabolite_profiling"
    assay = pd.read_csv(root / f"a_{stem}.txt", sep="\t", dtype=str)
    maf = f"m_{stem}_v2_maf.tsv"
    if set(assay["Metabolite Assignment File"]) != {maf}:
        raise ValueError("Assignment file reference does not match assay")
    if set(assay["Parameter Value[Scan polarity]"]) != {mode}:
        raise ValueError("Polarity mismatch")
    names = assay.set_index("Sample Name", verify_integrity=True)["MS Assay Name"]
    matched = list(names.loc[samples])
    if len(set(matched)) != len(samples):
        raise ValueError("Multiple samples mapped to a single assay")
    return matched, root / maf


def load_serum(root: Path, harmonize: bool = False) -> tuple[Arm, Record]:
    frame = pd.read_csv(root / "s_MTBLS9119.txt", sep="\t", dtype=str)
    kind = frame["Characteristics[Sample type]"]
    sample = frame.loc[kind == "experimental sample"]
    ids = list(sample["Sample Name"])
    if sample["Sample Name"].isna().any() or len(ids) != len(set(ids)) or not ids:
        raise ValueError("Serum samples missing or duplicated")
    classes = sample["Factor Value[Cohort]"]
    if set(classes) != {"COPD-FE", "COPD-NE"}:
        raise ValueError("Unrecognised serum phenotype")
    y = (classes == "COPD-FE").to_numpy(dtype=float)
    audit: Record = {
        "experimental": len(ids),
        "pooled_qc_excluded": int((kind == "pooled quality control sample").sum()),
        "frequent": int(y.sum()),
        "nonfrequent": int(len(ids) - y.sum()),
    }
    features = []
    names = []
    accessions = []
    for mode in ("negative", "positive"):
        selected, path = assay_names(root, mode, ids)
        table = pd.read_csv(path, sep="\t")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream, delimiter="\t"))
        if any(columns.count(k) != 1 for k in selected):
            raise ValueError("Missing or ambiguous assignment columns")
        measurements = table.loc[:, selected].to_numpy(dtype=float).T
        features.append(measurements)
        accessions.extend(table["database"].tolist())
        for i, compound in enumerate(table["metabolite_identification"]):
            names.append(f"{mode}.{i+1}.{compound}")
        audit[mode] = {
            "features": len(table),
            "missing": int(np.isnan(measurements).sum()),
            "zeros": int((measurements == 0).sum()),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    keys = tuple(subject("MTBLS9119", item) for item in ids)
    if harmonize:
        names = list(compound_names(accessions, names))
    panel = Panel(np.column_stack(features), tuple(names))
    arm = Arm("III", keys, {"E": panel}, y, "III", "serum")
    audit["total_features"] = len(names)
    return arm, audit
