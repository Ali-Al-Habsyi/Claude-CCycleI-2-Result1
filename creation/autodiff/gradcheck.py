"""Finite-difference verification of analytic gradients.

All checks run in float64.  ``check_gradients`` compares the reverse-mode
gradient of a scalar function with central differences on a random subset of
coordinates of every input tensor and reports the worst relative error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .tensor import Tensor


@dataclass
class GradCheckReport:
    name: str
    max_abs_error: float
    max_rel_error: float
    n_checked: int
    passed: bool
    details: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "n_checked": self.n_checked,
            "passed": self.passed,
        }


def numerical_gradient(f: Callable[[], float], tensor: Tensor, indices: Sequence[tuple], eps: float = 1e-6) -> np.ndarray:
    values = np.zeros(len(indices))
    for k, idx in enumerate(indices):
        original = tensor.data[idx]
        tensor.data[idx] = original + eps
        f_plus = f()
        tensor.data[idx] = original - eps
        f_minus = f()
        tensor.data[idx] = original
        values[k] = (f_plus - f_minus) / (2.0 * eps)
    return values


def check_gradients(
    fn: Callable[[], Tensor],
    tensors: Sequence[Tensor],
    name: str = "op",
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    max_elements: int = 48,
    rng: Optional[np.random.Generator] = None,
) -> GradCheckReport:
    """Compare autodiff gradients of the scalar ``fn()`` w.r.t. ``tensors``."""
    rng = rng if rng is not None else np.random.default_rng(0)
    for t in tensors:
        if t.data.dtype != np.float64:
            raise TypeError("gradient checks must run in float64")
        t.grad = None
    out = fn()
    out.backward()
    analytic = [None if t.grad is None else t.grad.copy() for t in tensors]

    def scalar() -> float:
        return float(fn().data)

    max_abs, max_rel, total = 0.0, 0.0, 0
    details = {}
    for i, t in enumerate(tensors):
        flat_count = t.data.size
        chosen = rng.choice(flat_count, size=min(max_elements, flat_count), replace=False)
        indices = [np.unravel_index(c, t.data.shape) for c in chosen]
        numeric = numerical_gradient(scalar, t, indices, eps)
        ana = np.zeros(len(indices)) if analytic[i] is None else np.array([analytic[i][idx] for idx in indices])
        abs_err = np.abs(ana - numeric)
        rel_err = abs_err / np.maximum(np.abs(numeric) + np.abs(ana), 1e-8)
        # relative error is only meaningful where the gradient is not tiny
        rel_err = np.where(abs_err < atol, 0.0, rel_err)
        details[f"tensor{i}_max_abs"] = float(abs_err.max())
        details[f"tensor{i}_max_rel"] = float(rel_err.max())
        max_abs = max(max_abs, float(abs_err.max()))
        max_rel = max(max_rel, float(rel_err.max()))
        total += len(indices)
    passed = max_rel < rtol or max_abs < atol
    return GradCheckReport(name, max_abs, max_rel, total, passed, details)


def check_many(cases: Dict[str, Callable[[], GradCheckReport]]) -> List[GradCheckReport]:
    return [case() for case in cases.values()]
