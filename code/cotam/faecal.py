from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook

from .assays import compound_names, subject
from .cohorts import Arm, Panel, no_overlap
from .protocol import Matrix, Record

SUPPLEMENT = "41467_2020_19701_MOESM5_ESM.xlsx"
COUNTS = "41467_2020_19701_MOESM6_ESM.xlsx"
SHEETS = {"I": "Metagenomic_scaled_read_counts", "II": "Validation_cohort_scaled_reads"}
INSTRUMENTS = {"I": "NextSeq 500", "II": "Illumina NovaSeq 6000"}
Row = tuple[Any, ...]


@dataclass(frozen=True)
class Specimen:
    alias: str
    participant: str
    biosample: str
    arm: str
    copd: int


def read_grid(book: Any, sheet: str) -> list[Row]:
    if sheet not in book.sheetnames:
        raise ValueError(f"Missing source sheet {sheet}")
    return list(book[sheet].values)


def columns(row: Row, required: tuple[str, ...]) -> list[int]:
    if any(row.count(name) != 1 for name in required):
        raise ValueError("Missing or ambiguous workbook header")
    return [row.index(name) for name in required]


def table(rows: list[Row], key: str, fields: tuple[str, ...]) -> dict[str, Row]:
    first, *positions = columns(rows[2], (key, *fields))
    result = {}
    for row in rows[3:]:
        if not any(value is not None for value in row):
            continue
        index = row[first]
        if not isinstance(index, str) or not index or index in result:
            raise ValueError("Invalid sample key in supplementary table")
        result[index] = tuple(row[pos] for pos in positions)
    return result


def runs_by_alias(path: Path) -> dict[str, tuple[str, str]]:
    assigned = {}
    samples = set()
    runs = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = csv.DictReader(stream, delimiter="\t")
        if not {"sample_alias", "sample_accession"} <= set(source.fieldnames or []):
            raise ValueError(
                "Refresh the ENA run table with sample aliases and BioSample accessions"
            )
        for row in source:
            if row["study_accession"] != "PRJNA562766":
                raise ValueError("ENA study mismatch")
            if row["library_strategy"] != "WGS":
                continue
            alias = row["sample_alias"]
            biosample = row["sample_accession"]
            run = row["run_accession"]
            if not alias or not biosample or not run:
                raise ValueError("Incomplete shotgun crosswalk")
            if alias in assigned or biosample in samples or run in runs:
                raise ValueError("Repeated sample or sequencing run")
            assigned[alias] = (biosample, row["instrument_model"])
            samples.add(biosample)
            runs.add(run)
    return assigned


def join_subjects(
    manifest: dict[str, Row],
    clinical: dict[str, Row],
    validation: list[Row],
    runs: dict[str, tuple[str, str]],
) -> dict[str, Specimen]:
    if manifest.keys() != runs.keys():
        raise ValueError("Supplementary Data 29 and ENA disagree on WGS membership")
    specs = {}
    observed = set()
    inferred: Counter[str] = Counter()
    for alias, (participant, biosample) in manifest.items():
        if not isinstance(participant, str) or not participant or participant in observed:
            raise ValueError("Duplicate study participant")
        observed.add(participant)
        if participant in clinical:
            arm = "I"
            diagnosis = clinical[participant][0]
            if diagnosis not in ("COPD", "Healthy"):
                raise ValueError("Unrecognized discovery phenotype")
        else:
            if not re.fullmatch(r"V[CH]\d+", participant):
                raise ValueError("No documented diagnosis or validation-arm code")
            arm = "II"
            diagnosis = "COPD" if participant.startswith("VC") else "Healthy"
            inferred[diagnosis] += 1
        if (biosample, INSTRUMENTS[arm]) != runs[alias]:
            raise ValueError("Sample, BioSample or platform mismatch")
        specs[alias] = Specimen(alias, participant, biosample, arm, int(diagnosis == "COPD"))
    if clinical.keys() != {s.participant for s in specs.values() if s.arm == "I"}:
        raise ValueError("Unmatched discovery medication records")
    totals = [row for row in validation if row and row[0] == "Individuals"]
    if len(totals) != 1:
        raise ValueError("Ambiguous validation cohort size")
    n = totals[0]
    for label in ("Healthy", "COPD"):
        position = columns(validation[2], (label,))[0]
        if n[position] != inferred[label]:
            raise ValueError("Validation coding conflicts with Supplementary Data 31")
    return specs


def genome_panel(grid: list[Row], members: list[Specimen]) -> Panel:
    header = grid[0]
    if header[0] != "genome" or len(header) != len(members) + 1:
        raise ValueError("Incorrect genome count matrix")
    order = columns(header, tuple(s.alias for s in members))
    features = []
    abundances = []
    for row in grid[1:]:
        if row[0] in ("Unmapped", "Unmapped reads"):
            continue
        if all(row[j] is None for j in order):
            if row[0] is None or str(row[0]).startswith("Read counts scaled"):
                continue
            raise ValueError("Entire genome row is empty")
        if not isinstance(row[0], str) or not row[0].strip():
            raise ValueError("Missing genome accession")
        features.append("genome." + row[0])
        abundances.append([row[j] for j in order])
    matrix = np.array(abundances, dtype=float).T
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("Invalid scaled reads")
    total = matrix.sum(1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("No mapped reads for one or more specimens")
    return Panel(matrix / total, tuple(features))


def faecal_metabolites(grid: list[Row], members: list[Specimen]) -> Panel:
    aliases = tuple(x.alias for x in members)
    positions = columns(grid[4], aliases)
    if set(positions) != set(range(min(positions), len(grid[4]))):
        raise ValueError("Unrecognized sample columns in Supplementary Data 24")
    for spec, j in zip(members, positions, strict=True):
        if grid[3][j] != spec.participant:
            raise ValueError("Metabolite alias and patient key disagree")
    identifier, hmdb, detected = columns(grid[4], ("COMP ID", "HMDB", "Number detected"))
    values = []
    local = []
    mapping = []
    for row in grid[5:]:
        if row[identifier] is None:
            if any(row[j] is not None for j in positions):
                raise ValueError("Unannotated metabolite row")
            continue
        levels = np.array([row[j] for j in positions], float)
        if int(np.isfinite(levels).sum()) != row[detected]:
            raise ValueError("Reported detection count does not match the measured columns")
        mapping.append(row[hmdb])
        local.append(f"faecal.{row[identifier]}")
        values.append(levels)
    if len(set(local)) != len(local):
        raise ValueError("Repeated metabolite identifier")
    return Panel(np.asarray(values).T, compound_names(mapping, local))


def clinical_coverage(clinical: dict[str, Row], spirometry: dict[str, Row]) -> Record:
    if clinical.keys() != spirometry.keys():
        raise ValueError("Partial patient linkage between medication and spirometry")
    ics = sum(row[1] in ("Y", "N") for row in clinical.values())
    fev = sum(isinstance(row[0], (int, float)) for row in spirometry.values())
    return {
        "ics_measured": ics,
        "fev1_percent_measured": fev,
        "complete_seven_covariate_panel": False,
    }


def load_faecal(root: Path) -> tuple[list[Arm], Record]:
    supplement = load_workbook(root / SUPPLEMENT, read_only=True, data_only=True)
    counts = load_workbook(root / COUNTS, read_only=True, data_only=True)
    try:
        medication = table(read_grid(supplement, "Supp. Data 2"), "ID", ("Type", "Steroid (ICS)"))
        spirometry = table(read_grid(supplement, "Supp. Data 4"), "ID", ("FEV1 % predict",))
        manifest = table(read_grid(supplement, "Supp. Data 29"), "Sample", ("ID", "BioSample"))
        validation = read_grid(supplement, "Supp. Data 31")
        specs = join_subjects(manifest, medication, validation, runs_by_alias(root / "runs.tsv"))
        result: Record = {
            "matched_wgs": len(specs),
            "clinical_coverage": clinical_coverage(medication, spirometry),
            "feature_definition": "Genome-size-scaled mapped read proportions. No taxonomic aggregation.",
            "functional": "Supplementary Data 22 reports enrichment by genome, not participant KEGG counts.",
            "labels": {
                "I": "Supplementary Data 2 Type joined through Data 29",
                "II": "Data 29 VC and VH coding inferred and checked against Data 31 totals",
            },
        }
        arms = []
        for name, sheet in SHEETS.items():
            members = [s for s in specs.values() if s.arm == name]
            panels = {"M": genome_panel(read_grid(counts, sheet), members)}
            if name == "I":
                panels["E"] = faecal_metabolites(read_grid(supplement, "Supp. Data 24"), members)
            y: Matrix = np.array([s.copd for s in members], float)
            keys = tuple(subject("PRJNA562766", s.biosample) for s in members)
            arm = Arm(name, keys, panels, y, name, INSTRUMENTS[name])
            result[name] = arm.summary()
            arms.append(arm)
        no_overlap(arms)
        return arms, result
    finally:
        supplement.close()
        counts.close()
