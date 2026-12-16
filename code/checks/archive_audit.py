from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from cotam.public import load_public

from .serum_audit import (
    Array,
    Row,
    check_selection,
    compare_metrics,
    document,
    independent_data,
    reference_logratios,
    trace_risk,
)


def singleton(directory: Path, pattern: str) -> Path:
    (path,) = directory.glob(pattern)
    return path


def unique_hmdb(values: pd.Series) -> dict[int, int]:
    strings = values.reset_index(drop=True).astype("string").str.strip().str.upper()
    parts = strings.str.split(",").explode().dropna().str.removeprefix("HMDB")
    numeric = pd.to_numeric(parts, errors="coerce").dropna().astype(int)
    indices = numeric[~numeric.duplicated(keep=False) & ~numeric.index.duplicated(keep=False)]
    return {int(value): int(index) for index, value in indices.items()}


def metadata(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, Row]:
    path = singleton(source, "*2020*MOESM5*.xlsx")
    tables = pd.read_excel(
        path, sheet_name=["Supp. Data 2", "Supp. Data 29", "Supp. Data 31"], header=2
    )
    runs = pd.read_table(source / "runs.tsv")
    wgs = runs.loc[runs.library_strategy.eq("WGS")].copy()
    merged = tables["Supp. Data 29"].merge(
        wgs,
        left_on=["Sample", "BioSample"],
        right_on=["sample_alias", "sample_accession"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if len(wgs) != len(merged) or not merged["_merge"].eq("both").all():
        raise AssertionError("ENA crosswalk is incomplete")
    patients = merged.join(
        tables["Supp. Data 2"].set_index("ID")["Type"], on="ID", validate="one_to_one"
    )
    discovery = patients.loc[patients.Type.notna()].copy()
    validation = patients.loc[patients.Type.isna()].copy()
    counts = (
        tables["Supp. Data 31"].set_index(tables["Supp. Data 31"].columns[0]).loc["Individuals"]
    )
    expected = {"C": counts["COPD"], "H": counts["Healthy"]}
    if validation.ID.str[1].value_counts().to_dict() != expected:
        raise AssertionError("Validation phenotype totals conflict")
    discovery["label"] = discovery.Type.map({"Healthy": 0, "COPD": 1})
    validation["label"] = validation.ID.str[1].map({"H": 0, "C": 1})
    chemistry = pd.read_excel(path, sheet_name="Supp. Data 24", header=4)
    alias = pd.read_excel(path, sheet_name="Supp. Data 24", header=None, nrows=5)
    observed = dict(zip(alias.iloc[4], alias.iloc[3], strict=True))
    if discovery.set_index("Sample").ID.to_dict() != {
        key: observed[key] for key in discovery.Sample
    }:
        raise AssertionError("Faecal measurement key mismatch")
    return discovery, validation, {"chemistry": chemistry, "wgs": len(wgs)}


def genome_frame(source: Path, participants: pd.DataFrame, sheet: str) -> pd.DataFrame:
    counts = pd.read_excel(singleton(source, "*2020*MOESM6*.xlsx"), sheet_name=sheet, index_col=0)
    counts = counts.dropna(how="all")
    mapped = counts.loc[~counts.index.str.startswith("Unmapped"), participants.Sample].T
    mapped.columns = "M.genome." + mapped.columns
    return mapped.div(mapped.sum(axis=1), axis=0)


def check_inputs(source: Path) -> tuple[dict[str, Array], dict[str, dict[str, pd.DataFrame]], Row]:
    first, second, observed = metadata(source)
    serum, empirical, _ = independent_data(source)
    y = {"I": first.label.to_numpy(float), "II": second.label.to_numpy(float), "III": empirical}
    genomes = {
        "I": genome_frame(source, first, "Metagenomic_scaled_read_counts"),
        "II": genome_frame(source, second, "Validation_cohort_scaled_reads"),
    }
    chemistry = observed.pop("chemistry")
    faecal = chemistry.loc[:, first.Sample].T.to_numpy(float)
    counts = chemistry["Number detected"].to_numpy()
    np.testing.assert_array_equal(np.isfinite(faecal).sum(axis=0), counts)
    measurements = {("I", "E"): faecal, ("III", "E"): serum}
    for arm, frame in genomes.items():
        measurements[arm, "M"] = frame.to_numpy(float)
    blood = pd.concat(
        [
            pd.read_table(singleton(source, f"m_*_{p}_*_v2_maf.tsv"))["database"]
            for p in ("negative", "positive")
        ],
        ignore_index=True,
    )
    left, right = unique_hmdb(chemistry["HMDB"]), unique_hmdb(blood)
    matched = left.keys() & right.keys()
    subjects = pd.read_table(source / "s_MTBLS9119.txt")
    keys = {
        "I": first.BioSample,
        "II": second.BioSample,
        "III": subjects.loc[
            subjects["Factor Value[Cohort]"].isin(["COPD-FE", "COPD-NE"]), "Sample Name"
        ],
    }
    arms, report = load_public(source)
    if set(y) != {a.name for a in arms} or len(matched) != report["hmdb_one_to_one"]:
        raise AssertionError("Unexpected subjects or chemistry overlap")
    for a in arms:
        accession = "MTBLS9119" if a.name == "III" else "PRJNA562766"
        expected = tuple(
            hashlib.sha256(f"{accession}|{key}".encode()).hexdigest() for key in keys[a.name]
        )
        if a.keys != expected or set(a.panels) != {
            k for cohort, k in measurements if cohort == a.name
        }:
            raise AssertionError("Participant order or panel coverage differs")
        np.testing.assert_array_equal(a.labels, y[a.name])
        for name, block in a.panels.items():
            np.testing.assert_allclose(
                block.values, measurements[a.name, name], rtol=1e-12, atol=0, equal_nan=True
            )
            if name == "M":
                if tuple("M." + n for n in block.names) != tuple(genomes[a.name].columns):
                    raise AssertionError("Incorrect genome annotation")
            else:
                positions = left if a.name == "I" else right
                for code in matched:
                    if block.names[positions[code]] != "HMDB" + str(code).zfill(7):
                        raise AssertionError("Shared metabolite row mismatch")
    observed.update(
        subjects={key: len(labels) for key, labels in y.items()},
        positives={key: int(labels.sum()) for key, labels in y.items()},
        linked_metabolites=len(matched),
        missing_faecal_cells=int(np.isnan(faecal).sum()),
        compared_cells=sum(int(a.size) for a in measurements.values()),
    )
    codes = [code for code in left if code in matched]
    names = ["E.HMDB" + str(code).zfill(7) for code in codes]
    compounds = {
        "I": pd.DataFrame(faecal[:, [left[code] for code in codes]], columns=names),
        "III": pd.DataFrame(serum[:, [right[code] for code in codes]], columns=names),
    }
    return y, {"genomes": genomes, "compounds": compounds}, observed


def donor_means(values: Array, neighbors: int) -> Array:
    result = values.copy()
    for i in np.flatnonzero(np.isnan(values).any(axis=1)):
        delta = values - values[i]
        seen = np.isfinite(delta).sum(axis=1)
        distances = np.divide(
            np.nansum(delta**2, axis=1), seen, out=np.full(len(values), np.inf), where=seen > 0
        )
        ranking = distances.argsort(kind="stable")
        for j in np.flatnonzero(np.isnan(values[i])):
            donors = [k for k in ranking if np.isfinite(distances[k]) and np.isfinite(values[k, j])]
            if donors:
                result[i, j] = np.mean(values[donors[:neighbors], j])
            else:
                result[i, j] = np.nanmean(values[:, j])
    if not np.isfinite(result).all():
        raise AssertionError("Insufficient reference measurements for donor imputation")
    return result


def replay_transfer(
    path: Path, protocol: Row, y: dict[str, Array], panels: dict[str, pd.DataFrame]
) -> Row:
    fold = document(path / "fold.json")["payload"]
    audit = fold["fit"]
    src = audit["fold"]["from"][0]
    dst = audit["fold"]["to"][0]
    cutoff = protocol["paper"]["prevalence"]
    eligible = {
        arm: frame.columns[(frame > 0).mean(axis=0) >= cutoff] for arm, frame in panels.items()
    }
    common = eligible["I"].intersection(eligible[dst if src == "I" else src], sort=False)
    snapshot = document(path / "trees.json")["state"]
    state = snapshot["fit"]
    kept = tuple(snapshot["metadata"]["columns"])
    if audit["method"] == "cotam":
        check_selection(audit, tuple(common), kept, protocol)
    elif tuple(common) != kept:
        raise AssertionError("Wrong common feature basis in the fitted booster")
    normalized = {}
    for name, frame in panels.items():
        values = frame.loc[:, common].to_numpy(float)
        complete = donor_means(values, protocol["defaults"]["neighbors"])
        z = reference_logratios(
            complete, np.arange(len(frame)), protocol["defaults"]["zero_fraction"]
        )
        normalized[name] = z[:, common.get_indexer(kept)]
    _, losses = trace_risk(state, normalized[src], y[src])
    scores, _ = trace_risk(state, normalized[dst], y[dst])
    error = np.max(np.abs(expit(scores) - fold["probabilities"]))
    gap = np.max(np.abs(np.array(losses) - state["history"]))
    if error > 1e-10 or gap > 1e-10 or np.any(np.diff(losses) >= 0):
        raise AssertionError("External tree replay failed")
    return {
        "direction": src + "_to_" + dst,
        "design": audit["fold"]["design"],
        "shared": len(common),
        "method": audit["method"],
        "trees": len(losses) - 1,
        "retained": len(kept),
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "max_loss_error": float(gap),
        "max_probability_error": float(error),
    }


def verify(source: Path, directory: Path) -> Row:
    y, panels, observed = check_inputs(source)
    spec = document(directory / "spec.json")
    config = spec["protocol"]
    seed = int(np.random.SeedSequence([config["defaults"]["seed"], 0]).generate_state(1)[0])
    expected = {}
    for arm, labels in y.items():
        split = StratifiedKFold(config["defaults"]["outer"], shuffle=True, random_state=seed)
        for number, (_, test) in enumerate(split.split(labels, labels)):
            expected[f"within_{arm}.{arm}_to_{arm}.{number}"] = labels[test]
    for design, other in (("genomes", "II"), ("compounds", "III")):
        for a, b in (("I", other), (other, "I")):
            expected[f"{design}.{a}_to_{b}.0"] = y[b]
    errors = []
    traces = []
    for key, labels in expected.items():
        group = directory / ("public." + key.split(".")[0])
        for method in ("cotam", "no_stability", "B4"):
            folder = group / f"{key}.{method}.0"
            result = document(folder / "fold.json")["payload"]
            fit = result["fit"]
            if fit["fold"]["key"] != key or fit["method"] != method:
                raise AssertionError("Unexpected training record")
            if len(fit["search"]["validation"]) != config["paper"]["trials"]:
                raise AssertionError("Wrong search budget")
            if method == "cotam" and len(fit["selection_counts"]) != config["paper"]["refits"]:
                raise AssertionError("Wrong resampling budget")
            errors.append(
                compare_metrics(labels, np.array(result["probabilities"]), result["metrics"])
            )
            design = key.split(".")[0]
            if design in panels and method != "B4":
                traces.append(replay_transfer(folder, config, y, panels[design]))
    if len(list(directory.glob("*/*/fold.json"))) != len(errors) or not any(
        t["trees"] for t in traces
    ):
        raise AssertionError("Unexpected study size or no transfer tree update")
    return {
        "status": "PASS",
        "crosswalk": observed,
        "folds": len(errors),
        "max_metric_error": max(errors),
        "transfer_replay": traces,
        "implementation_sha256": spec["implementation"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconcile public tables and cross-check fitted folds"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = verify(args.source, args.directory)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
