from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import numpy as np
import torch

from .boost import Ensemble
from .protocol import Record, set_seed


def encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Unsupported output type")


def canonical(data: Any) -> bytes:
    return json.dumps(
        data,
        sort_keys=True,
        allow_nan=False,
        default=encode,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(content)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(payload + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def load_json(path: Path) -> Record:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("Expected mapping")
    return data


def save_fit(path: Path, model: Ensemble, metadata: Record) -> None:
    state: Any = np.random.get_state(legacy=True)
    snapshot = {
        "fit": model.record(),
        "metadata": metadata,
        "torch": torch.get_rng_state().tolist(),
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), *state[2:]],
    }
    write_json(path, {"sha256": digest(snapshot), "state": snapshot})


def restore_fit(path: Path) -> tuple[Ensemble, Record]:
    envelope = load_json(path)
    state = envelope["state"]
    if digest(state) != envelope["sha256"]:
        raise ValueError("Training state checksum mismatch")
    fit = Ensemble.restore(state["fit"])
    set_seed(fit.seed)
    version, values, gauss = state["python"]
    random.setstate((version, tuple(values), gauss))
    algo, keys, pos, used, cached = state["numpy"]
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, used, cached))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    return fit, state["metadata"]


@contextmanager
def timed(metrics: Record, stage: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        metrics[stage] = metrics.get(stage, 0.0) + perf_counter() - start
