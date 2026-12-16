from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .alignment import Solution, align
from .attention import neural_fit
from .boost import heldout_scores
from .chemistry import Prepared, prepare
from .comparators import Unavailable, evaluate_baseline, foundation
from .design import Fold, internal, subsamples
from .protocol import Hyper, Matrix, Protocol, Record, derive

BASELINES = tuple("B" + str(i) for i in range(1, 14))
COMPARATORS = BASELINES + ("random", "majority", "cohort", "rank", "clr_only")
BACKBONES = ("attention", "mlp", "foundation")


@dataclass(frozen=True)
class Choice:
    parameters: Hyper
    risks: list[float]
    winner: int
    gamma_path: list[float]


def mode_for(method: str) -> str:
    if method in ("prior", "post", "rank", "clr_only"):
        return method
    if method == "B11":
        return "scale"
    if method in COMPARATORS or method == "no_clr":
        return "raw"
    return "clr"


def alternate(
    method: str, solution: Solution, y: Matrix, p: Protocol, h: Hyper, seed: int
) -> tuple[Matrix, Record]:
    frame = solution.design
    if not frame.x.shape[1]:
        raise Unavailable("No retained columns for alternate learner")
    if method == "foundation":
        prob = foundation(frame.x, y, frame.held, p.defaults, seed)
        return prob, dict(backbone=method)
    return neural_fit(method, frame.x, y, frame.held, p.defaults, h, seed)


def cross_entropy(y: Matrix, prob: Matrix) -> float:
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or prob.shape != y.shape:
        raise ValueError("Invalid validation probabilities")
    correct = np.where(y == 1, prob, 1 - prob)
    return float(-np.log(np.clip(correct, 1e-12, 1.0)).mean())


def validation_frames(
    fold: Fold, method: str, p: Protocol, seed: int, draw: int | None
) -> list[tuple[Prepared, Matrix]]:
    frames = []
    for split in internal(fold.source, p.defaults.inner, seed, "tuning"):
        frame = prepare(
            split.source,
            fold.target,
            split.target,
            p,
            mode_for(method),
            derive(seed, split.number),
            draw,
            method == "covariate_interactions",
        )
        truth = np.concatenate([a.labels for a in split.target])
        frames.append((frame, truth))
    return frames


def tune(fold: Fold, method: str, p: Protocol, seed: int, draw: int | None = None) -> Choice:
    frames = validation_frames(fold, method, p, seed, draw)
    options = p.candidates(seed)
    risks = []
    paths = []
    for i, h in enumerate(options):
        scores = []
        gammas = []
        for j, (frame, truth) in enumerate(frames):
            state = derive(seed, i, j)
            if method in COMPARATORS:
                prob = evaluate_baseline(method, frame, h, p.defaults, state)
            else:
                fit = align(frame, h, p, method, state, truth)
                gammas.append(fit.gamma)
                if method in BACKBONES:
                    prob, _ = alternate(method, fit, frame.y, p, h, state)
                else:
                    prob = heldout_scores(fit.model, fit.design.held)
            scores.append(cross_entropy(truth, prob))
        risks.append(float(np.mean(scores)))
        paths.append(gammas)
    winner = int(np.argmin(risks))
    best = options[winner]
    if paths[winner]:
        best = replace(best, gamma=float(np.median(paths[winner])))
    return Choice(best, risks, winner, paths[winner])


@dataclass(frozen=True)
class Stability:
    frequencies: dict[str, float]
    retained: set[str]
    sizes: list[int]

    def curve(self, cutoffs: list[float]) -> Record:
        return {
            str(c): {
                tag: sum(
                    value >= c and feature.startswith(tag + ".")
                    for feature, value in self.frequencies.items()
                )
                for tag in ("M", "E", "C")
            }
            for c in cutoffs
        }


def stability(
    fold: Fold,
    method: str,
    p: Protocol,
    h: Hyper,
    seed: int,
    frame: Prepared,
    draw: int | None = None,
) -> Stability:
    universe = {
        tag + "." + col
        for tag, columns in frame.names.items()
        if tag in ("M", "E", "C")
        for col in columns
    }
    samples = subsamples(fold.source, p.paper.refits, p.paper.fraction, seed)
    selected: Counter[str] = Counter()
    sizes = []
    for j, arms in enumerate(samples):
        local = derive(seed, j)
        block = prepare(
            arms,
            fold.target,
            arms,
            p,
            mode_for(method),
            local,
            draw,
            method == "covariate_interactions",
        )
        fit = align(block, h, p, method, local)
        active = fit.active()
        selected.update(active & universe)
        sizes.append(len(active))
    frequency = {name: selected[name] / len(samples) for name in sorted(universe)}
    keep = {name for name, rate in frequency.items() if rate >= p.paper.keep}
    return Stability(frequency, keep, sizes)
