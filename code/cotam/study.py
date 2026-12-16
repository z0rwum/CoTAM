from __future__ import annotations

import argparse
import hashlib
import logging
import resource
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from joblib import Parallel, delayed, parallel_config

from .cohorts import Arm, read_cohorts
from .comparators import Unavailable
from .contrasts import Result, summarize
from .deposits import load_serum, sequence_inventory
from .experiments import Run, Series, plan, specification
from .metrics import evaluate, proportions
from .protocol import Protocol, Record, derive, load_protocol
from .public import load_public
from .reporting import export_tables
from .storage import digest, load_json, write_json
from .training import Evaluation, fit_fold
from .uncertainty import Observations

logger = logging.getLogger("cotam")


def source_digest() -> str:
    folder = Path(__file__).parent
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.iterdir()
        if p.suffix in (".py", ".yaml")
    }
    return digest(hashes)


def dataset_digest(arms: list[Arm]) -> str:
    hasher = hashlib.sha256()
    for a in arms:
        hasher.update(digest([a.name, a.keys, a.region, a.platform]).encode())
        hasher.update(a.labels.astype("<f8").tobytes())
        for tag, block in sorted(a.panels.items()):
            hasher.update(digest([tag, block.names]).encode())
            hasher.update(block.values.astype("<f8").tobytes())
    return hasher.hexdigest()


def peak_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def inputs(root: Path, experiment: str, p: Protocol) -> tuple[list[Arm], Record]:
    if experiment == "public":
        return load_public(root)
    if experiment == "serum":
        serum, record = load_serum(root)
        return [serum], {"MTBLS9119": record, "scope": "serum-only methodological check"}
    arms, flow = read_cohorts(root, p.paper)
    pairs = [(int(a.labels.sum()), len(a.labels)) for a in arms if a.name in ("III", "IV")]
    flow["event_proportions"] = proportions(pairs[0], pairs[1])
    return arms, flow


def multiple_runs(job: Run, p: Protocol) -> Evaluation:
    scores = []
    choices = []
    for i in range(p.defaults.imputation_draws):
        model = fit_fold(job.fold, job.method, p, derive(job.seed, i), draw=i)
        scores.append(model.probability)
        choices.append(model.details["search"])
    averaged = np.mean(scores, axis=0)
    info = {
        "draws": len(scores),
        "parameters": choices,
        "method": job.method,
        "fold": job.fold.metadata(),
        "mean_between_draw_variance": float(np.var(scores, axis=0, ddof=1).mean()),
    }
    return Evaluation(averaged, info)


def measured(job: Run, p: Protocol, directory: Path) -> Evaluation:
    started = perf_counter()
    if job.method == "multiple":
        out = multiple_runs(job, p)
    else:
        out = fit_fold(job.fold, job.method, p, job.seed, directory / "trees.json")
    out.details["elapsed_seconds"] = perf_counter() - started
    out.details["process_peak_bytes"] = peak_bytes()
    return out


def result_record(job: Run, ev: Evaluation) -> Result:
    targets = job.fold.target
    keys = tuple(k for arm in targets for k in arm.keys)
    y = np.concatenate([arm.labels for arm in targets])
    groups = tuple(arm.name for arm in targets for _ in arm.keys)
    observations = Observations(keys, y, ev.probability, groups)
    return Result(job, observations, ev.details)


def execute(job: Run, folder: Path, p: Protocol, identity: str, resume: bool) -> Result:
    target = folder / job.key()
    path = target / "fold.json"
    marker = digest(
        [identity, job.key(), job.seed, dataset_digest(job.fold.source + job.fold.target)]
    )
    if resume and path.exists():
        saved = load_json(path)
        payload = saved["payload"]
        if digest(payload) != saved["checksum"] or saved["identity"] != marker:
            raise ValueError("Saved analysis does not match inputs or protocol")
        prior = Evaluation(np.array(payload["probabilities"], dtype=float), payload["fit"])
        return result_record(job, prior)
    evaluated = measured(job, p, target)
    observation = result_record(job, evaluated)
    y = observation.observed.labels
    metrics = evaluate(y, evaluated.probability, p)
    payload = {
        "probabilities": evaluated.probability.tolist(),
        "metrics": metrics,
        "fit": evaluated.details,
    }
    write_json(path, {"identity": marker, "checksum": digest(payload), "payload": payload})
    return observation


def process_run(
    job: Run, output: Path, p: Protocol, identity: str, resume: bool
) -> Result | Record:
    torch.set_num_threads(p.defaults.threads)
    try:
        return execute(job, output, p, identity, resume)
    except Unavailable as exc:
        return {"key": job.key(), "status": "BLOCKED", "reason": exc.reason}


def analyze(
    series: Series, folder: Path, p: Protocol, identity: str, resume: bool, workers: int = 1
) -> Record:
    results = []
    blocked = []
    output = folder / series.name
    if not series.folds:
        blocked.append({"reason": "No compatible ordered pair", "status": "BLOCKED"})
    jobs = series.jobs(p)
    logger.info("Fitting %s with %d jobs", series.name, len(jobs))
    if workers < 1:
        raise ValueError("Supply a positive worker count")
    with parallel_config(backend="loky", inner_max_num_threads=p.defaults.threads):
        outputs = Parallel(n_jobs=workers)(
            delayed(process_run)(job, output, p, identity, resume) for job in jobs
        )
    for result in outputs:
        if isinstance(result, Result):
            results.append(result)
        else:
            blocked.append(result)
    data = summarize(series, results, blocked, p)
    write_json(output / "summary.json", data)
    return data


def run_analysis(
    root: Path, output: Path, experiment: str, p: Protocol, resume: bool = False, workers: int = 1
) -> Record:
    torch.set_num_threads(p.defaults.threads)
    if output.resolve() == root.resolve():
        raise ValueError("Keep working outputs separate from source tables")
    arms, flow = inputs(root, experiment, p)
    settings = asdict(p)
    weight = p.defaults.foundation_weights
    if weight:
        settings["defaults"]["foundation_weights"] = hashlib.sha256(
            Path(weight).read_bytes()
        ).hexdigest()
    run = {
        "data": dataset_digest(arms),
        "implementation": source_digest(),
        "protocol": settings,
        "experiment": experiment,
    }
    marker = digest(run)
    folder = output / experiment
    run_file = folder / "spec.json"
    if run_file.exists():
        if not resume:
            raise FileExistsError("Analysis directory exists. Use resume for matching runs.")
        if digest(load_json(run_file)) != marker:
            raise ValueError("Analysis inputs have changed")
    write_json(run_file, run)
    write_json(folder / "cohorts.json", flow)
    tables = []
    for series in plan(arms, experiment, p):
        report = analyze(series, folder, p, marker, resume, workers)
        tables.append(report)
    catalog = export_tables(folder, tables)
    result = {
        "experiments": [t["series"] for t in tables],
        "tables": catalog,
        "blocked": [item for table in tables for item in table["blocked"]],
    }
    if experiment == "public":
        result.update(scope=flow["scope"], unavailable=flow["unavailable"])
    write_json(folder / "index.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired omic transfer experiments")
    parser.add_argument("experiment", choices=[*specification(), "inventory"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", action="append", dest="overrides", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.experiment == "inventory":
        write_json(args.out / "sequencing.json", sequence_inventory(args.data))
        return
    settings = load_protocol(args.config, args.overrides)
    summary = run_analysis(
        args.data, args.out, args.experiment, settings, args.resume, args.workers
    )
    if summary["blocked"]:
        logger.warning("%d evaluations blocked", len(summary["blocked"]))


if __name__ == "__main__":
    main()
