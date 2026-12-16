from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Iterable


def subject(study: str, code: str) -> str:
    if not code or not code.strip():
        raise ValueError("Missing participant reference")
    return hashlib.sha256((study + "|" + code).encode()).hexdigest()


def compound_names(accessions: Iterable[object], fallback: list[str]) -> tuple[str, ...]:
    parsed: list[str | None] = []
    evidence: Counter[str] = Counter()
    for cell in accessions:
        tokens = re.findall(r"HMDB(\d+)", str(cell).upper())
        canonical = [f"HMDB{int(token):07d}" for token in tokens]
        evidence.update(canonical)
        if len(canonical) == 1 and re.fullmatch(r"HMDB\d+", str(cell).strip(), re.I):
            parsed.append(canonical[0])
        else:
            parsed.append(None)
    names = []
    for identifier, local in zip(parsed, fallback, strict=True):
        if identifier is not None and evidence[identifier] == 1:
            names.append(identifier)
        else:
            names.append(local)
    if len(set(names)) != len(names):
        raise ValueError("Metabolite annotation would conflate distinct measurements")
    return tuple(names)
