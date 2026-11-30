"""Serialisation helpers (numpy-aware JSON), timers and seeding."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Any, Dict

import numpy as np


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if not np.isfinite(value) else value
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict())
    return obj


def save_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(to_jsonable(payload), fh, indent=1)


def load_json(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)


@contextmanager
def timer(store: Dict[str, float], key: str):
    t0 = time.time()
    yield
    store[key] = store.get(key, 0.0) + time.time() - t0


def seed_everything(seed: int) -> np.random.Generator:
    from ..nn import init
    init.seed(seed)
    return np.random.default_rng(seed)
