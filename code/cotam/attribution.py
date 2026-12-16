from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from .boost import Ensemble
from .protocol import Matrix, Record


@dataclass(frozen=True)
class PathLeaf:
    amount: float
    known: dict[int, Matrix]
    missing: dict[int, float]

    def coalition(self, players: tuple[int, ...], rows: int) -> Matrix:
        table = np.full((1 << len(players), rows), self.amount, dtype=float)
        for j, column in enumerate(players):
            observed = self.known[column]
            marginal = self.missing[column]
            for index, row in enumerate(table):
                row *= observed if index & (1 << j) else marginal
        return table


def paths(root: Record, x: Matrix) -> list[PathLeaf]:
    leaves = []

    def visit(node: Record, known: dict[int, Matrix], missing: dict[int, float]) -> None:
        if "leaf_value" in node:
            leaves.append(PathLeaf(node["leaf_value"], known, missing))
            return
        column = int(node["split_feature"])
        comparison = x[:, column] <= node["threshold"]
        parent = node["internal_count"]
        for key, mask in (("left_child", comparison), ("right_child", ~comparison)):
            child = node[key]
            count = child.get("leaf_count", child.get("internal_count"))
            if count is None or not 0 < count <= parent:
                raise ValueError("Invalid tree path coverage")
            indicator = known.get(column, np.ones(len(x))) * mask
            fraction = missing.get(column, 1.0) * count / parent
            visit(child, {**known, column: indicator}, {**missing, column: fraction})

    visit(root, {}, {})
    return leaves


@dataclass(frozen=True)
class Effects:
    base: float
    marginal: Matrix
    joint: dict[tuple[int, int], Matrix]

    def summarize(self, features: Matrix, names: tuple[str, ...], limit: int) -> Record:
        main: list[Record] = []
        for i, name in enumerate(names):
            x = features[:, i]
            attribution = self.marginal[:, i]
            scale = float(x.std())
            if scale > 0:
                effect = float(((x - x.mean()) / scale) @ attribution / len(x))
            else:
                effect = None
            main.append(
                dict(
                    feature=name,
                    standardized_effect=effect,
                    mean_absolute=float(np.abs(attribution).mean()),
                )
            )
        pairs: list[Record] = []
        for (i, j), values in self.joint.items():
            pairs.append(
                dict(
                    first=names[i],
                    second=names[j],
                    mean_absolute=float(np.abs(values).mean()),
                    signed=float(values.mean()),
                )
            )
        main.sort(key=lambda item: item["mean_absolute"], reverse=True)
        pairs.sort(key=lambda item: item["mean_absolute"], reverse=True)
        return {"base": self.base, "main": main, "taxon_metabolite": pairs[:limit]}


def explain(model: Ensemble, x: Matrix, tags: tuple[str, ...]) -> Effects:
    base = model.intercept
    contributions = np.zeros_like(x)
    pairs: dict[tuple[int, int], Matrix] = {}
    for tree in model.stages:
        for leaf in paths(tree.structure, x):
            players = tuple(sorted(leaf.known))
            m = len(players)
            values = leaf.coalition(players, len(x)) * tree.step
            base += float(values[0, 0])
            for i, column in enumerate(players):
                bit = 1 << i
                for index in range(len(values)):
                    if index & bit:
                        continue
                    size = index.bit_count()
                    weight = 1 / (m * comb(m - 1, size))
                    contributions[:, column] += weight * (values[index | bit] - values[index])
            for i, j in combinations(range(m), 2):
                left, right = players[i], players[j]
                if {tags[left], tags[right]} != {"M", "E"}:
                    continue
                entry = pairs.setdefault((left, right), np.zeros(len(x)))
                a, b = 1 << i, 1 << j
                for index in range(len(values)):
                    if index & (a | b):
                        continue
                    size = index.bit_count()
                    weight = 1 / (2 * (m - 1) * comb(m - 2, size))
                    entry += weight * (
                        values[index | a | b]
                        - values[index | a]
                        - values[index | b]
                        + values[index]
                    )
    if not np.allclose(base + contributions.sum(1), model.margins(x), atol=1e-8):
        raise ArithmeticError("Attribution efficiency violation")
    return Effects(base, contributions, pairs)


def summarize_signatures(records: list[Record]) -> Record:
    values: dict[str, list[float]] = {}
    stability: dict[str, list[float]] = {}
    for row in records:
        for entry in row.get("attribution", {}).get("main", []):
            effect = entry["standardized_effect"]
            if effect is not None:
                values.setdefault(entry["feature"], []).append(effect)
        for key, frequency in row.get("stability", {}).items():
            stability.setdefault(key, []).append(frequency)
    out = []
    for name in sorted(values.keys() | stability.keys()):
        effects = np.array(values.get(name, []))
        frequencies = stability.get(name, [])
        consistent = None
        if len(effects) > 1:
            consistent = bool((effects > 0).all() or (effects < 0).all())
        out.append(
            dict(
                name=name,
                evaluable_folds=len(effects),
                direction_agreement=consistent,
                average_effect=float(effects.mean()) if effects.size else None,
                selection_folds=len(frequencies),
                selection=float(np.mean(frequencies)) if frequencies else None,
            )
        )
    return {"signatures": out}
