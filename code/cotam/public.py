from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .cohorts import Arm, no_overlap
from .deposits import load_serum
from .faecal import load_faecal
from .plasma import PLASMA_SOURCE, source_window
from .protocol import Record


def shared_chemistry(first: Arm, third: Arm) -> tuple[str, ...]:
    eligible = set(third.panels["E"].names)
    common = tuple(n for n in first.panels["E"].names if n.startswith("HMDB") and n in eligible)
    if len(common) < 2:
        raise ValueError("Insufficient one-to-one metabolite identifiers for CLR transfer")
    return common


def load_public(root: Path) -> tuple[list[Arm], Record]:
    faecal, counts = load_faecal(root)
    serum, summary = load_serum(root, harmonize=True)
    arms = [*faecal, serum]
    no_overlap(arms)
    matched = shared_chemistry(faecal[0], serum)
    report = {
        "PRJNA562766": counts,
        "MTBLS9119": {**summary, "III": serum.summary()},
        "OMIX011501": source_window(root / PLASMA_SOURCE),
        "scope": "Exploratory deposited measurements. No annual event analysis.",
        "hmdb_one_to_one": len(matched),
        "subjects": sum(len(arm.keys) for arm in arms),
        "unavailable": {
            "clinical": "Seven linked covariates absent",
            "II_E": "No matched faecal metabolite table for the validation arm",
            "II_III": "No common measured block",
            "IV": "No verified annual endpoint mapping",
        },
    }
    return arms, report


def pair_inputs(arms: list[Arm], block: str) -> list[Arm]:
    by_name = {arm.name: arm for arm in arms}
    if block not in ("M", "E"):
        raise ValueError("Expected a metagenome or metabolome panel")
    first = by_name["I"]
    other = by_name["II" if block == "M" else "III"]
    if block == "E":
        names = shared_chemistry(first, other)
    else:
        available = set(other.panels["M"].names)
        names = tuple(name for name in first.panels["M"].names if name in available)
        if len(names) < 2:
            raise ValueError("No common mapped genome basis")
    return [replace(arm, panels={block: arm.panels[block].select(names)}) for arm in (first, other)]
