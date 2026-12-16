from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .alignment import align
from .attribution import explain
from .boost import heldout_scores
from .chemistry import prepare
from .comparators import evaluate_baseline
from .design import Fold
from .protocol import Matrix, Protocol, Record, derive, set_seed
from .selection import BACKBONES, COMPARATORS, alternate, mode_for, stability, tune
from .storage import restore_fit, save_fit, timed


@dataclass(frozen=True)
class Evaluation:
    probability: Matrix
    details: Record


def fit_fold(
    fold: Fold,
    method: str,
    p: Protocol,
    seed: int,
    state: Path | None = None,
    draw: int | None = None,
) -> Evaluation:
    set_seed(seed)
    times: Record = {}
    with timed(times, "tuning"):
        choice = tune(fold, method, p, seed, draw)
    h = choice.parameters
    with timed(times, "chemistry"):
        data = prepare(
            fold.source,
            fold.target,
            fold.target,
            p,
            mode_for(method),
            seed,
            draw,
            method == "covariate_interactions",
        )
    audit: Record = {
        "method": method,
        "seed": seed,
        "fold": fold.metadata(),
        "timings": times,
        "search": {
            "winner": choice.winner,
            "validation": choice.risks,
            "validation_gamma": choice.gamma_path,
            "parameters": asdict(h),
        },
        "feature_counts": data.counts,
    }
    if method in COMPARATORS:
        with timed(times, "comparator"):
            scores = evaluate_baseline(method, data, h, p.defaults, seed)
        return Evaluation(scores, audit)
    keep = None
    if method != "no_stability":
        with timed(times, "selection"):
            stable = stability(fold, method, p, h, derive(seed, 37), data, draw)
        keep = stable.retained
        audit["stability"] = stable.frequencies
        audit["selection_counts"] = stable.sizes
        audit["thresholds"] = stable.curve([0.5, 0.6, p.paper.keep, 0.8, 0.9, 1.0])
    with timed(times, "alignment_and_boost"):
        fit = align(data, h, p, method, seed, selected=keep)
    audit["alignment"] = fit.details()
    frame = fit.design
    if method in BACKBONES:
        with timed(times, "alternate_fit"):
            scores, info = alternate(method, fit, data.y, p, h, seed)
        audit["alternate"] = info
    else:
        scores = heldout_scores(fit.model, frame.held)
        if method == "cotam":
            with timed(times, "attribution"):
                terms = explain(fit.model, frame.held, frame.tags)
                audit["attribution"] = terms.summarize(
                    frame.held, frame.names, p.defaults.interaction_limit
                )
        if state is not None:
            metadata = {
                "columns": frame.names,
                "weights": frame.weights,
                "method": method,
                "gamma": fit.gamma,
                "fold": fold.key(),
                "parameters": asdict(h),
            }
            save_fit(state, fit.model, metadata)
            restored, stored = restore_fit(state)
            checked = heldout_scores(restored, frame.held)
            if not np.array_equal(checked, scores) or tuple(stored["columns"]) != frame.names:
                raise ArithmeticError("Round trip altered held-out scores or feature order")
            audit["reload_max_error"] = float(np.max(np.abs(checked - scores)))
    return Evaluation(scores, audit)
