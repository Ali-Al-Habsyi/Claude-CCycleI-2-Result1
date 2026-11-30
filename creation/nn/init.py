"""Weight initialisation schemes."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from ..autodiff.tensor import get_default_dtype

_GLOBAL_RNG = {"rng": np.random.default_rng(0)}


def seed(value: int) -> None:
    _GLOBAL_RNG["rng"] = np.random.default_rng(value)


def get_rng(rng: Optional[np.random.Generator] = None) -> np.random.Generator:
    return rng if rng is not None else _GLOBAL_RNG["rng"]


def _fans(shape: Tuple[int, ...]):
    if len(shape) == 2:
        return shape[0], shape[1]
    receptive = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    return shape[1] * receptive, shape[0] * receptive


def xavier_uniform(shape, gain: float = 1.0, rng=None) -> np.ndarray:
    fan_in, fan_out = _fans(shape)
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return get_rng(rng).uniform(-bound, bound, size=shape).astype(get_default_dtype())


def xavier_normal(shape, gain: float = 1.0, rng=None) -> np.ndarray:
    fan_in, fan_out = _fans(shape)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return (get_rng(rng).normal(size=shape) * std).astype(get_default_dtype())


def kaiming_normal(shape, gain: float = math.sqrt(2.0), rng=None, fan_mode: str = "in") -> np.ndarray:
    fan_in, fan_out = _fans(shape)
    fan = fan_in if fan_mode == "in" else fan_out
    return (get_rng(rng).normal(size=shape) * gain / math.sqrt(fan)).astype(get_default_dtype())


def orthogonal(shape, gain: float = 1.0, rng=None) -> np.ndarray:
    rows = shape[0]
    cols = int(np.prod(shape[1:]))
    a = get_rng(rng).normal(size=(max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return (gain * q[:rows, :cols].reshape(shape)).astype(get_default_dtype())


def normal(shape, std: float = 0.02, rng=None) -> np.ndarray:
    return (get_rng(rng).normal(size=shape) * std).astype(get_default_dtype())


def uniform(shape, low: float, high: float, rng=None) -> np.ndarray:
    return get_rng(rng).uniform(low, high, size=shape).astype(get_default_dtype())


def zeros(shape) -> np.ndarray:
    return np.zeros(shape, dtype=get_default_dtype())


def ones(shape) -> np.ndarray:
    return np.ones(shape, dtype=get_default_dtype())


INITIALIZERS = {
    "xavier": xavier_uniform,
    "xavier_uniform": xavier_uniform,
    "xavier_normal": xavier_normal,
    "kaiming": kaiming_normal,
    "orthogonal": orthogonal,
    "normal": normal,
}


def initialize(name: str, shape, rng=None, **kwargs) -> np.ndarray:
    if name not in INITIALIZERS:
        raise KeyError(f"unknown initializer {name}")
    return INITIALIZERS[name](shape, rng=rng, **kwargs)
